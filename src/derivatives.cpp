#include <derivatives/derivatives.hpp>
#include <cmath>
#include <unordered_set>
#include <vector>
#include <stack>
#include <ranges>

namespace derivatives
{
    Value operator+(const Value &lhs, const Value &rhs)
    {
        bool track = lhs._node->track || rhs._node->track;
        double d = lhs._node->data + rhs._node->data;
        auto backFn = [](const Value::Node &v)
        {
            // y = a + b
            // a.g += y.g
            // b.g += y.g
            if (v.lhs && v.lhs->track)
            {
                v.lhs->gradient += v.gradient;
            }
            if (v.rhs && v.rhs->track)
            {
                v.rhs->gradient += v.gradient;
            }
        };
        return Value{d, track, ValueOp::ADD,
                     track ? lhs._node : nullptr,
                     track ? rhs._node : nullptr,
                     backFn};
    }

    Value operator-(const Value &lhs, const Value &rhs)
    {
        bool track = lhs._node->track || rhs._node->track;
        double d = lhs._node->data - rhs._node->data;
        auto backFn = [](const Value::Node &v)
        {
            // y = a - b
            // a.g += y.g
            // b.g -= y.g
            if (v.lhs && v.lhs->track)
            {
                v.lhs->gradient += v.gradient;
            }
            if (v.rhs && v.rhs->track)
            {
                v.rhs->gradient -= v.gradient;
            }
        };
        return Value{d, track, ValueOp::SUBTRACT,
                     track ? lhs._node : nullptr,
                     track ? rhs._node : nullptr,
                     backFn};
    }

    Value operator-(const Value &val)
    {
        bool track = val._node->track;
        double d = -val._node->data;
        auto backFn = [](const Value::Node &v)
        {
            // y = - b
            // b.g -= y.g
            if (v.lhs && v.lhs->track)
            {
                v.lhs->gradient -= v.gradient;
            }
        };
        return Value{d, track, ValueOp::NEGATION,
                     track ? val._node : nullptr,
                     nullptr,
                     backFn};
    }

    Value operator*(const Value &lhs, const Value &rhs)
    {
        bool track = lhs._node->track || rhs._node->track;
        double d = lhs._node->data * rhs._node->data;
        auto backFn = [](const Value::Node &v)
        {
            // y = a*b
            // a.g += b*y.g
            // b.g += a*y.g
            if (v.lhs && v.lhs->track)
            {
                v.lhs->gradient += v.rhs->data * v.gradient;
            }
            if (v.rhs && v.rhs->track)
            {
                v.rhs->gradient += v.lhs->data * v.gradient;
            }
        };
        return Value{d, track, ValueOp::MULTIPLY,
                     track ? lhs._node : nullptr,
                     track ? rhs._node : nullptr,
                     backFn};
    }

    Value operator/(const Value &lhs, const Value &rhs)
    {
        bool track = lhs._node->track || rhs._node->track;
        double d = lhs._node->data / rhs._node->data;
        auto backFn = [](const Value::Node &v)
        {
            // y = a/b
            // a.g += 1/b * y.grad
            // b.g += -a/b^2 * y.grad
            if (v.lhs && v.lhs->track)
            {
                v.lhs->gradient += v.gradient / v.rhs->data;
            }
            if (v.rhs && v.rhs->track)
            {
                v.rhs->gradient -= v.lhs->data * v.gradient / (v.rhs->data * v.rhs->data);
            }
        };
        return Value{d, track, ValueOp::DIVIDE,
                     track ? lhs._node : nullptr,
                     track ? rhs._node : nullptr,
                     backFn};
    }

    Value operator^(const Value &lhs, const Value &rhs)
    {
        bool track = lhs._node->track || rhs._node->track;
        double d = std::pow(lhs._node->data, rhs._node->data);
        auto backFn = [](const Value::Node &v)
        {
            // y = a^b
            // a.grad += b*a^(b-1) * y.grad
            // b.grad += ln(a) * a^b * y.grad
            if (v.lhs && v.lhs->track)
            {
                v.lhs->gradient += v.rhs->data * std::pow(v.lhs->data, v.rhs->data - 1) * v.gradient;
            }
            if (v.rhs && v.rhs->track)
            {
                v.rhs->gradient += std::log(v.lhs->data) * v.data * v.gradient;
            }
        };
        return Value{d, track, ValueOp::EXPONENT,
                     track ? lhs._node : nullptr,
                     track ? rhs._node : nullptr,
                     backFn};
    }

    void Value::backward()
    {
        std::vector<Value::Node*> topoNodes;
        std::unordered_set<Value::Node*> visited;

        auto postOrder = [&](this auto&& self, Value::Node* node){
            if (!node || !node->track || !visited.insert(node).second) return;
            self(node->lhs.get());
            self(node->rhs.get());
            topoNodes.push_back(node);
        };

        if (_node) {
            postOrder(_node.get());
            // seed
            _node->gradient = 1.0;
        }

        for(const auto& node: topoNodes | std::views::reverse) {
            if (node->backfn) node->backfn(*node);
        }

    }

    double Value::grad() const
    {
        if (this->_node)
        {
            return this->_node->gradient;
        }
        return 0;
    }
    double Value::data() const
    {
        if (this->_node)
        {
            return this->_node->data;
        }
        return 0;
    }

    void Value::reset()
    {
        std::unordered_set<Node *> visited;
        auto dfs = [&visited](this auto &&self, Node *node) -> void
        {
            if (!node || !visited.insert(node).second)
            {
                return;
            }
            node->gradient = 0.0;
            self(node->lhs.get());
            self(node->rhs.get());
        };
        dfs(_node.get());
    }
}