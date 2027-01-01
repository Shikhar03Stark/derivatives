#include <print>
#include <derivatives/derivatives.hpp>

namespace d = derivatives;

int main(int argc, char **argv) {
    auto a = d::Value{2, true};
    auto b = d::Value{5, true};
    auto y1 = a^2;
    auto y2 = a*b + a + b;
    auto y3 = 4/a;
    auto y4 = 10^b;

    for(auto y: {y1, y2, y3, y4}) {
        y.backward();
        std::print("a.grad = {} , b.grad = {}\n", a.grad(), b.grad());
        y.reset();
    }
    return 0;
}
