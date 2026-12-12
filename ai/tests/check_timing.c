#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "pmdu_ai.h"

/* The last frame crosses the uint32_t timer boundary. */
static void check_frame(uint32_t end, uint32_t delay) {
    float voltage[PMDU_WIN], current[PMDU_WIN], commands[5];
    for (int i = 0; i < PMDU_WIN; ++i) {
        voltage[i] = 24.f;
        current[i] = 1.f;
    }
    pmdu_command_t packets[5];
    for (int i = 0; i < 5; ++i) {
        float value = commands[i] = 0.1f * (i + 1);
        uint32_t t = end - 80 + 20 * i;
        packets[4-i] = (pmdu_command_t){t, t+delay, value, value, value, value};
    }
    pmdu_window_t w = {voltage, current, current, current, current, current,
                       current, current, current, current, commands, commands,
                       commands, commands, 6, 9.f};
    pmdu_alarm_state_t a, ref;
    pmdu_feat_state_t f, fref;
    pmdu_result_t got, expected;
    pmdu_alarm_init(&a);
    pmdu_alarm_init(&ref);
    pmdu_feat_init(&f);
    pmdu_feat_init(&fref);
    pmdu_step(&w, &fref, &ref, &expected);
    assert(pmdu_step_timed(&w, end, end-1, packets, 5, 100, &f, &a, &got) == PMDU_WAITING);
    if (delay) {
        assert(pmdu_step_timed(&w, end, end+delay-1, packets, 5, 100, &f, &a, &got) == PMDU_WAITING);
        assert(pmdu_step_timed(&w, end, end+delay, packets, 5, delay-1, &f, &a, &got) == PMDU_MISSING);
    }
    assert(pmdu_step_timed(&w, end, end+100, packets, 4, 100, &f, &a, &got) == PMDU_MISSING);
    pmdu_command_t original = packets[0];
    packets[0] = packets[1];
    assert(pmdu_step_timed(&w, end, end+100, packets, 5, 100, &f, &a, &got) == PMDU_INVALID);
    packets[0] = original;
    packets[0].a = NAN;
    assert(pmdu_step_timed(&w, end, end+100, packets, 5, 100, &f, &a, &got) == PMDU_INVALID);
    packets[0] = original;
    assert(a.n_seen == 0 && !f.have_prev);
    assert(pmdu_step_timed(&w, end, end+delay, packets, 5, 100, &f, &a, &got) == PMDU_READY);
    assert(a.n_seen == 1 && got.alarm == expected.alarm);
    assert(pmdu_step_timed(&w, end, end+delay, packets, 5, 100, &f, &a, &got) == PMDU_INVALID);
    assert(a.n_seen == 1);
    assert(!memcmp(got.feat, expected.feat, sizeof got.feat));
}

int main(void) {
    check_frame(100, 0);
    check_frame(100, 20);
    check_frame(100, 60);
    check_frame(40, 100);
    printf("Alarm state: %zu bytes\n", sizeof(pmdu_alarm_state_t));
    return 0;
}
