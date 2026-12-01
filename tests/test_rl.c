#include <tensorc/rl.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint32_t seed;
    size_t action;
    int fail_reset;
    int fail_step;
    int bad_reward;
    int closes;
} test_env_state;

static int env_reset(void *data, uint32_t seed, float *observation) {
    test_env_state *state = (test_env_state *)data;
    state->seed = seed;
    observation[0] = 1.0f;
    observation[1] = -1.0f;
    return !state->fail_reset;
}

static int env_step(void *data, size_t action, float *observation,
                    float *reward, int *terminated, int *truncated) {
    test_env_state *state = (test_env_state *)data;
    state->action = action;
    observation[0] = 0.25f;
    observation[1] = 0.75f;
    *reward = state->bad_reward ? NAN : 2.0f;
    *terminated = 0;
    *truncated = 1;
    return !state->fail_step;
}

static void env_close(void *data) {
    ++((test_env_state *)data)->closes;
}

static int test_env_api(void) {
    test_env_state state = {0};
    tc_env env = {
        .observation_size = 2,
        .action_count = 2,
        .user_data = &state,
        .reset = env_reset,
        .step = env_step,
        .close = env_close,
    };
    float observation[2] = {0}, reward = -1.0f;
    int terminated = -1, truncated = -1;
    int ok = tc_env_reset(&env, 17, observation) && state.seed == 17 &&
             observation[0] == 1.0f && observation[1] == -1.0f;
    state.fail_reset = 1;
    ok = ok && !tc_env_reset(&env, 18, observation);
    state.fail_reset = 0;
    ok = ok && !tc_env_step(&env, 2, observation, &reward,
                            &terminated, &truncated);
    ok = ok && tc_env_step(&env, 1, observation, &reward,
                           &terminated, &truncated) && state.action == 1 &&
         reward == 2.0f && !terminated && truncated &&
         observation[0] == 0.25f && observation[1] == 0.75f;
    state.fail_step = 1;
    ok = ok && !tc_env_step(&env, 0, observation, &reward,
                            &terminated, &truncated);
    state.fail_step = 0;
    state.bad_reward = 1;
    ok = ok && !tc_env_step(&env, 0, observation, &reward,
                            &terminated, &truncated);
    tc_env_close(&env);
    ok = ok && state.closes == 1 && !env.observation_size && !env.action_count &&
         !env.user_data && !env.reset && !env.step && !env.close;
    tc_env_close(&env);
    tc_env_close(NULL);
    return ok && state.closes == 1;
}

static int test_dqn_api(void) {
    const tc_dqn_config config = {
        .observation_size = 2,
        .action_count = 2,
        .hidden_size = 4,
        .replay_capacity = 2,
        .batch_size = 2,
        .target_update_interval = 1,
        .learning_rate = 0.001f,
        .discount_factor = 0.9f,
        .seed = 7,
    };
    const float state[] = {0.0f, 1.0f};
    const float next_state[] = {1.0f, 0.0f};
    const float invalid_state[] = {NAN, 0.0f};
    tc_dqn_config invalid_config = config;
    invalid_config.batch_size = 0;
    tc_dqn_agent *agent = tc_dqn_agent_create(&config);
    float loss = -1.0f;
    size_t action = 99;
    int ok = agent && tc_dqn_replay_size(NULL) == 0 &&
             tc_dqn_train_step(NULL, &loss) == TC_DQN_TRAIN_ERROR && loss == 0.0f &&
             tc_dqn_train_step(agent, NULL) == TC_DQN_TRAIN_ERROR &&
             tc_dqn_train_step(agent, &loss) == TC_DQN_TRAIN_NOT_READY && loss == 0.0f &&
             tc_dqn_select_action(agent, state, 1.0f, &action) && action < 2 &&
             !tc_dqn_select_action(agent, invalid_state, 0.0f, &action) &&
             !tc_dqn_select_action(agent, state, 1.1f, &action) &&
             !tc_dqn_remember(agent, state, 2, 1.0f, next_state, 0) &&
             !tc_dqn_remember(agent, state, 0, NAN, next_state, 0) &&
             !tc_dqn_remember(agent, state, 0, 1.0f, next_state, 2) &&
             tc_dqn_replay_size(agent) == 0;
    ok = ok && tc_dqn_remember(agent, state, 0, 1.0f, next_state, 0) &&
         tc_dqn_remember(agent, next_state, 1, -1.0f, state, 1) &&
         tc_dqn_replay_size(agent) == 2 &&
         tc_dqn_train_step(agent, &loss) == TC_DQN_TRAIN_UPDATED && isfinite(loss) &&
         tc_dqn_sync_target(agent) &&
         tc_dqn_remember(agent, state, 1, 0.5f, next_state, 0) &&
         tc_dqn_replay_size(agent) == 2 &&
         tc_dqn_train_step(agent, &loss) == TC_DQN_TRAIN_UPDATED && isfinite(loss);
    tc_dqn_agent_free(agent);
    tc_dqn_agent_free(NULL);
    return ok && !tc_dqn_agent_create(NULL) &&
           !tc_dqn_agent_create(&invalid_config);
}

int main(void) {
    const int env_ok = test_env_api();
    const int dqn_ok = test_dqn_api();
    printf("env: %s\n", env_ok ? "ok" : "error");
    printf("dqn: %s\n", dqn_ok ? "ok" : "error");
    return env_ok && dqn_ok ? 0 : 1;
}
