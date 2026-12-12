/*
 * pmdu_ai.h — reference C implementation of the PMDU diagnostic layer (advisory only).
 *
 *   raw samples (one 100 ms window) --> pmdu_features() --> 32 features
 *   features --> physics rules score   (pmdu_rules_score)
 *   features --> INT8 autoencoder score (pmdu_ae_score)
 *   both     --> pmdu_step(): 0.5 s smoothing, hybrid score, 3-window persistence
 *
 * Plain C99, no malloc. Intended for a Cortex-M4F (STM32G4 class)
 * and tested on a PC (see test_main.c). Model constants are generated into
 * pmdu_model_data.h by scripts/export_mcu.py. This layer never touches the protection path.
 */
#ifndef PMDU_AI_H
#define PMDU_AI_H
#include <stdint.h>

#define PMDU_WIN        500   /* samples per window (100 ms at 5 kHz) */
#define PMDU_CMD_PER_WIN  5   /* flight-controller commands per window (50 Hz) */
#define PMDU_N_FEAT      32
#define PMDU_SMOOTH       5
#define PMDU_PERSIST      3
#define PMDU_LATCH      100   /* windows (10 s) an alarm episode is held after the raw alarm drops */
#define PMDU_HISTORY    300   /* 30 s of four ESC symptom scores */
#define PMDU_UNKNOWN    (-1)
#define PMDU_RULE_AE    (-1)
#define PMDU_RULE_HISTORY (-2)

typedef struct {
    const float *v_pack, *i_pack, *i_esc_a, *i_esc_b, *i_fc, *v_fc, *i_tel, *i_cam, *v_cam, *t_board; /* PMDU_WIN each */
    const float *cmd_a, *cmd_b, *cmd_mean, *cmd_p15;                                                   /* PMDU_CMD_PER_WIN each */
    int   n_cells;
    float cam_setpoint;
} pmdu_window_t;

typedef struct {
    int   have_prev;
    float prev_vm, prev_im, prev_pa, prev_pb, prev_pp;
    float r_e, r_ref;
    int   r_ref_set, n_armed;
} pmdu_feat_state_t;

typedef struct {
    float ring_rules[PMDU_SMOOTH], ring_ae[PMDU_SMOOTH];
    int   n_seen, run;
    uint32_t last_end_ms;
    int have_time;
    int rule_group[PMDU_SMOOTH], rule_index[PMDU_SMOOTH];
    float esc_ring[4][PMDU_SMOOTH], history[4][PMDU_HISTORY];
    float scratch[PMDU_HISTORY], center[4], mad[4];
    int have_ref, labels[PMDU_SMOOTH], count, cursor, shown;
    int hold;            /* windows left in the current alarm episode after the raw alarm dropped */
} pmdu_alarm_state_t;

typedef struct {
    float feat[PMDU_N_FEAT];
    float rules_score, ae_score, hybrid_score;
    int   armed, alarm;
    int   latched;   /* alarm episode: 1 while alarm is set and for PMDU_LATCH windows after it drops.
                        This is the flag for the flight controller and the display; ER-6 counts its rising edges. */
    int   top_group; /* PMDU_UNKNOWN means warning active but source uncertain */
    int   top_rule;  /* rule index, PMDU_RULE_AE or PMDU_RULE_HISTORY */
    int   ae_group;  /* unmodified INT8 group for comparison */
    float group_error[9]; /* mean squared error in model group order */
} pmdu_result_t;

/* Source and receipt times use one monotonic millisecond clock.
 * A frame covers (end_ms - 100, end_ms]. The caller retains the sensor data
 * and supplies received commands for this frame only, in any arrival order.
 * Call frames in order. Only READY writes the result and advances state.
 * Retry WAITING with the same frame. After a dropped frame reset both states
 * before continuing. Intervals must be shorter than 2^31 ms. */
typedef struct {
    uint32_t sent_ms, received_ms;
    float a, b, mean, p15;
} pmdu_command_t;
typedef enum { PMDU_READY, PMDU_WAITING, PMDU_INVALID, PMDU_MISSING } pmdu_sync_t;

pmdu_sync_t pmdu_step_timed(const pmdu_window_t *sensors, uint32_t end_ms, uint32_t now_ms,
                            const pmdu_command_t *packets, int count, uint32_t timeout_ms,
                            pmdu_feat_state_t *fs, pmdu_alarm_state_t *as, pmdu_result_t *result);

void  pmdu_feat_init(pmdu_feat_state_t *st);
void  pmdu_features(const pmdu_window_t *w, pmdu_feat_state_t *st, float out[PMDU_N_FEAT]);
float pmdu_rules_score(const float f[PMDU_N_FEAT], int *esc_branch);  /* esc_branch: 0 = A, 1 = B, may be NULL */
float pmdu_ae_score(const float f[PMDU_N_FEAT], int *top_group);
void  pmdu_alarm_init(pmdu_alarm_state_t *a);
void  pmdu_step(const pmdu_window_t *w, pmdu_feat_state_t *fs, pmdu_alarm_state_t *as, pmdu_result_t *res);
const char *pmdu_group_name(int g);   /* "battery", "ESC A", ... */

#endif
