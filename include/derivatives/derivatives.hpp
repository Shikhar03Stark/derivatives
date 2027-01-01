#pragma once
#include <memory>

namespace derivatives {

    enum class ValueOp {
        ADD,
        SUBTRACT,
        NEGATION,
        MULTIPLY,
        DIVIDE,
        EXPONENT,
        IDENTITY,
    };

    class Value {
        struct Node {
            std::shared_ptr<Node> lhs;
            std::shared_ptr<Node> rhs;
            double data;
            double gradient = 0.0;
            ValueOp op;
            bool no_track;
        };

        std::shared_ptr<Node> _node;
        Value(double data, bool no_track, ValueOp op)
        : _node(std::make_shared<Node>(Node{
            .data = data,
            .no_track = no_track,
            .op = op
        })){}

        public:
        Value(double data, bool no_track = true)
        : Value(data, no_track, ValueOp::IDENTITY) {}

        void backward();
        double grad();
        double data();

        friend Value operator+(const Value& lhs, const Value& rhs);
        friend Value operator-(const Value& lhs, const Value& rhs);
        friend Value operator*(const Value& lhs, const Value& rhs);
        friend Value operator/(const Value& lhs, const Value& rhs);
        friend Value operator^(const Value& lhs, const Value& rhs);

    };
}