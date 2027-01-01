#include <gtest/gtest.h>
#include <cmath>
#include <derivatives/derivatives.hpp>

namespace d = derivatives;

TEST(Derivatives, Addition) {
    d::Value a{2.0, true};
    d::Value b{5.0, true};
    auto y = a + b;
    y.backward();

    EXPECT_DOUBLE_EQ(y.data(), 7.0);
    EXPECT_DOUBLE_EQ(a.grad(), 1.0);
    EXPECT_DOUBLE_EQ(b.grad(), 1.0);
}

TEST(Derivatives, MultiplicationAndDiamond) {
    d::Value a{2.0, true};
    d::Value b{5.0, true};
    auto y = a * b + a + b;
    y.backward();

    EXPECT_DOUBLE_EQ(y.data(), 17.0);
    EXPECT_DOUBLE_EQ(a.grad(), 6.0);
    EXPECT_DOUBLE_EQ(b.grad(), 3.0);
}

TEST(Derivatives, Division) {
    d::Value a{2.0, true};
    auto y = 4.0 / a;
    y.backward();

    EXPECT_DOUBLE_EQ(y.data(), 2.0);
    EXPECT_DOUBLE_EQ(a.grad(), -1.0);
}

TEST(Derivatives, Exponent) {
    d::Value a{2.0, true};
    d::Value b{5.0, true};

    auto y1 = a.pow(2.0);
    y1.backward();
    EXPECT_DOUBLE_EQ(y1.data(), 4.0);
    EXPECT_DOUBLE_EQ(a.grad(), 4.0);

    auto y2 = d::Value{10.0} ^ b;
    y2.backward();
    EXPECT_DOUBLE_EQ(y2.data(), 100000.0);
    EXPECT_NEAR(b.grad(), 100000.0 * std::log(10.0), 1e-6);
}
