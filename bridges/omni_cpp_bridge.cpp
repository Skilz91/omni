// C++ Native Bridge for OMNI v2.7.0 (Executes standalone compiled OMNI binaries or CLI)
#include <cstdlib>
#include <iostream>

int main() {
    std::cout << "[C++ Host] Invoking OMNI Neuro-Symbolic Engine..." << std::endl;
    int status = std::system("omni run ee_compe_controller.ai");
    return status;
}
