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
            using BackFn = void(*)(const Node&);
            std::shared_ptr<Node> lhs;
            std::shared_ptr<Node> rhs;
            double data;
            double gradient = 0.0;
            ValueOp op;
            bool track;
            BackFn backfn;
        };

        std::shared_ptr<Node> _node;
        Value(double data, bool track, ValueOp op,
              std::shared_ptr<Node> lhs = nullptr,
              std::shared_ptr<Node> rhs = nullptr,
              Node::BackFn backfn = nullptr)
        : _node(std::make_shared<Node>(Node{
            .lhs = std::move(lhs),
            .rhs = std::move(rhs),
            .data = data,
            .op = op,
            .track = track,
            .backfn = backfn,
        })){}

        public:
        Value(double data, bool track = false)
        : Value(data, track, ValueOp::IDENTITY) {}

        void backward();
        double grad() const;
        double data() const;
        void reset();

        // helper funcs
        Value pow(double exponent) {
            return *this ^ exponent;
        }

        friend Value operator+(const Value& lhs, const Value& rhs);
        friend Value operator-(const Value& lhs, const Value& rhs);
        friend Value operator-(const Value& val);
        friend Value operator*(const Value& lhs, const Value& rhs);
        friend Value operator/(const Value& lhs, const Value& rhs);
        friend Value operator^(const Value& lhs, const Value& rhs);

    };
}