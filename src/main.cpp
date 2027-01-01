#include <iostream>
#include <print>
#include <derivatives/derivatives.hpp>

namespace d = derivatives;

int main(int argc, char **argv) {
    auto x = d::Value{1};
    auto z = d::Value{2};
    auto y = x + z;
    std::println("Hello World");
    return 0;
}
