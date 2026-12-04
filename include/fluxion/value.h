#pragma once

#include <memory>
#include <vector>

namespace fluxion {

    enum class Operation {
        add,
        mult,
        leaf,
        relu,
        tanh
    };

    struct Node {
        Node(double val) : value(val) {}

        double value;
        double gradient {0};

        std::vector<std::shared_ptr<Node>> inputs;
        Operation operation { Operation::leaf };
    };

    class Value{
    public:

        Value(double value) : ptr(std::make_shared<Node>(value)) {}

        inline double getValue() const {
            return ptr->value;
        }

        inline double getGrad() const {
            return ptr->gradient;
        }

        void backward();

        friend Value operator+(const Value& v1, const Value& v2);
        friend Value operator*(const Value& v1, const Value& v2);
        friend Value relu(const Value& v);
        friend Value tanh(const Value& v);

    private:
        std::shared_ptr<Node> ptr;
    };

    Value operator+(const Value& v1, const Value& v2);
    Value operator*(const Value& v1, const Value& v2);

    Value relu(const Value& v);
    Value tanh(const Value& v);
}
