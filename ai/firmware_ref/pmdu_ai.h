/*
 * pmdu_ai.h — reference C implementation of the PMDU diagnostic layer (advisory only).
 *
 *   raw samples (one 100 ms window) --> pmdu_features() --> 32 features
 *   features --> physics rules score   (pmdu_rules_score)
 *   features --> INT8 autoencoder score (pmdu_ae_score)
 *   both     --> pmdu_alarm_step(): 0.5 s smoothing, hybrid score, 3-window persistence
 *
 * Plain C99, no malloc, float32 + int8/int32 only: runs on a Cortex-M4F (STM32G4 class)
 * and on a PC for verification (see test_main.c). Model constants are generated into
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
} pmdu_alarm_state_t;

typedef struct {
    float feat[PMDU_N_FEAT];
    float rules_score, ae_score, hybrid_score;
    int   armed, alarm;
    int   top_group;          /* index into PMDU_GROUP_NAMES: sub-system named by the term that drives the hybrid score
                                 (top rule if the rules term is larger, else the AE group; ESC branch from the rules) */
} pmdu_result_t;

void  pmdu_feat_init(pmdu_feat_state_t *st);
void  pmdu_features(const pmdu_window_t *w, pmdu_feat_state_t *st, float out[PMDU_N_FEAT]);
float pmdu_rules_score(const float f[PMDU_N_FEAT], int *esc_branch);  /* esc_branch: 0 = A, 1 = B, may be NULL */
float pmdu_ae_score(const float f[PMDU_N_FEAT], int *top_group);
void  pmdu_alarm_init(pmdu_alarm_state_t *a);
void  pmdu_step(const pmdu_window_t *w, pmdu_feat_state_t *fs, pmdu_alarm_state_t *as, pmdu_result_t *res);
const char *pmdu_group_name(int g);   /* "battery", "ESC A", ... */

#endif
