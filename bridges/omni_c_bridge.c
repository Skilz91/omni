// Pure C Bridge for OMNI v2.7.0 (Invokes compiled native OMNI binaries or CLI)
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    printf("[C Host] Calling OMNI Neuro-Symbolic Engine...\n");
    int status = system("omni run industrial_agent.ai");
    if (status != 0) {
        fprintf(stderr, "[C Host] OMNI execution failed.\n");
        return 1;
    }
    return 0;
}
