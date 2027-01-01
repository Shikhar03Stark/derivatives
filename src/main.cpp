#include <iostream>
#include <print>
#include <derivatives/derivatives.hpp>

namespace d = derivatives;

int main(int argc, char **argv) {
    auto x = d::Value{1};
    auto z = d::Value{2};
    auto y = x + z;
    auto y2 = z.pow(2) + y*y + 5;
    std::print("x = {}\nz = {}\ny = {}\ny2 = {}\n", x.data(), z.data(), y.data(), y2.data());
    return 0;
}
