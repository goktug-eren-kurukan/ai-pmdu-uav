/* test_main.c — runs the C diagnostic layer over a raw test-vector file and writes a CSV
 * usage: pmdu_test <tv.bin> <out.csv>
 * tv.bin: int32 n_windows, int32 n_cells, float32 cam_setpoint, then per window
 *         10 x 500 float32 (v_pack,i_pack,i_esc_a,i_esc_b,i_fc,v_fc,i_tel,i_cam,v_cam,t_board)
 *         + 4 x 5 float32 commands (cmd_a,cmd_b,cmd_mean,cmd_p15)                                  */
#include <stdio.h>
#include <stdlib.h>
#include "pmdu_ai.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s tv.bin out.csv\n", argv[0]); return 1; }
    FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[2], "w");
    if (!fi || !fo) { perror("open"); return 1; }
    int32_t nw, nc; float cam;
    if (fread(&nw, 4, 1, fi) != 1 || fread(&nc, 4, 1, fi) != 1 || fread(&cam, 4, 1, fi) != 1) return 1;
    const int per = 10 * PMDU_WIN + 4 * PMDU_CMD_PER_WIN;
    float *buf = malloc(sizeof(float) * per);
    pmdu_feat_state_t fs; pmdu_alarm_state_t as; pmdu_result_t r;
    pmdu_feat_init(&fs); pmdu_alarm_init(&as);
    for (int k = 0; k < PMDU_N_FEAT; k++) fprintf(fo, "f%d,", k);
    fprintf(fo, "rules,ae,hybrid,armed,alarm,top_group,top_rule,ae_group,g0,g1,g2,g3,g4,g5,g6,g7,g8,latched\n");
    int first_alarm = -1;
    for (int w = 0; w < nw; w++) {
        if (fread(buf, sizeof(float), per, fi) != (size_t)per) return 1;
        pmdu_window_t win = {
            buf + 0 * PMDU_WIN, buf + 1 * PMDU_WIN, buf + 2 * PMDU_WIN, buf + 3 * PMDU_WIN, buf + 4 * PMDU_WIN,
            buf + 5 * PMDU_WIN, buf + 6 * PMDU_WIN, buf + 7 * PMDU_WIN, buf + 8 * PMDU_WIN, buf + 9 * PMDU_WIN,
            buf + 10 * PMDU_WIN, buf + 10 * PMDU_WIN + 5, buf + 10 * PMDU_WIN + 10, buf + 10 * PMDU_WIN + 15,
            nc, cam };
        pmdu_step(&win, &fs, &as, &r);
        for (int k = 0; k < PMDU_N_FEAT; k++) fprintf(fo, "%.9g,", r.feat[k]);
        fprintf(fo, "%.9g,%.9g,%.9g,%d,%d,%d,%d,%d", r.rules_score, r.ae_score, r.hybrid_score, r.armed, r.alarm, r.top_group, r.top_rule, r.ae_group);
        for (int g = 0; g < 9; g++) fprintf(fo, ",%.9g", r.group_error[g]);
        fprintf(fo, ",%d", r.latched);
        fputc('\n', fo);
        if (r.alarm && first_alarm < 0) {
            first_alarm = w;
            printf("first alarm at window %d (t = %.1f s), explanation: %s\n", w, w * 0.1, pmdu_group_name(r.top_group));
        }
    }
    if (first_alarm < 0) printf("no alarm in %d windows\n", nw);
    free(buf); fclose(fi); fclose(fo);
    return 0;
}
