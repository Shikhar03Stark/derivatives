#include <derivatives/derivatives.hpp>

namespace derivatives
{
    Value operator+(const Value &lhs, const Value &rhs)
    {
        return Value{0};
    }
    
    Value operator-(const Value &lhs, const Value &rhs)
    {
        return Value(0);
    }

    Value operator*(const Value &lhs, const Value &rhs)
    {
        return Value(0);
    }

    Value operator/(const Value &lhs, const Value &rhs)
    {
        return Value(0);
    }

    Value operator^(const Value &lhs, const Value &rhs)
    {
        return Value(0);
    }

    void Value::backward()
    {
    }

    double Value::grad()
    {
        if (this->_node)
        {
            return this->_node.get()->gradient;
        }
        return 0;
    }
    double Value::data()
    {
        if (this->_node)
        {
            return this->_node.get()->data;
        }
        return 0;
    }
}