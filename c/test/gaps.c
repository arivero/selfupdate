/* From c: cc -O2 -D_GNU_SOURCE -fopenmp -ffunction-sections test/gaps.c model.c states.c ops_cpu.c -Wl,--gc-sections -lm -o gaps && OMP_NUM_THREADS=1 ./gaps */
#define main sweep_main
#include "../sweep.c"
#undef main
#include <assert.h>

int main(void)
{
    char line[] = "{\"history\":[0,1,2,3,4,5,6,7,8,9,10,11],\"rows\":\"KKDDTTDTKTAA\"}";
    const Json *j = json_parse(line);
    Model m = {.tokens = 12};
    Item x = history_item(&m, json_get(j,"history"), json_get(j,"rows"));
    const long map[] = {0,1,4,5,7,8,9,10,11};
    const int want[] = {100,101,4,5,7,105,9,10,11};
    assert(x.n == 12 && x.k == 9 && x.answer == 7 && x.early == 3);
    for (int r=0; r<9; r++) assert(x.seen[r] == map[r] && x.teacher[x.seen[r]] == map[r]);
    for (int half=0; half<2; half++) {
        Options o = {.states = half ? "short" : "ram"};
        long tl[] = {2,12}, el[] = {3,7}, yl[] = {1,9};
        States t = waiting(&o,2,tl,4,0), e = waiting(&o,2,el,4,0), y = waiting(&o,2,yl,4,0);
        float full[48], local[28], out[36];
        for (int v=0; v<48; v++) full[v] = v;
        for (int v=0; v<28; v++) local[v] = 400+v;
        states_in(&t,2,full,12,4);
        states_in(&e,3,local,7,4);
        targets(&x,1,&y,&t,&e,4);
        states_out(&y,1,out,9,4);
        for (int v=0; v<36; v++) assert(out[v] == 4*want[v/4] + v%4);
    }
    puts("gaps PASS");
}
