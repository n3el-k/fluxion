#include <fluxion/value.h>

#include <unordered_set>
#include <ranges>
#include <cmath>

namespace fluxion {

    Value operator+(const Value& v1, const Value& v2) {
        
        Value out {v1.getValue() + v2.getValue()};
        out.ptr->inputs.push_back(v1.ptr);
        out.ptr->inputs.push_back(v2.ptr);
        out.ptr->operation = Operation::add;

        return out;
    }

    Value operator*(const Value& v1, const Value& v2) {

        Value out {v1.getValue() * v2.getValue()};
        out.ptr->inputs.push_back(v1.ptr);
        out.ptr->inputs.push_back(v2.ptr);
        out.ptr->operation = Operation::mult;

        return out;
    }

    Value relu(const Value& v)
    {
        Value out { (v.getValue() <= 0) ? 0.0 : v.getValue() };
        out.ptr->inputs.push_back(v.ptr);
        out.ptr->operation = Operation::relu;
        
        return out;
    }

    Value tanh(const Value& v)
    {
        Value out { std::tanh(v.getValue()) };
        out.ptr->inputs.push_back(v.ptr);
        out.ptr->operation = Operation::tanh;

        return out;
    }

    namespace {

        void passGradient(Node* node) {

            switch (node->operation) {
                case Operation::leaf:
                    break;
                case Operation::add:
                    node->inputs[0]->gradient += node->gradient;
                    node->inputs[1]->gradient += node->gradient;
                    break;
                case Operation::mult:
                    node->inputs[0]->gradient += node->gradient * node->inputs[1]->value;
                    node->inputs[1]->gradient += node->gradient * node->inputs[0]->value;
                    break;
                case Operation::relu:
                    if (node->inputs[0]->value > 0) {
                        node->inputs[0]->gradient += node->gradient;
                    } // otherwise 0 * node->gradient = 0. 
                    break;
                case Operation::tanh:
                    node->inputs[0]->gradient += node->gradient * (1-(node->value)*(node->value));
                    break;
            }
        }

        void visit(Node* node, std::unordered_set<Node*>& set, std::vector<Node*>& list) {
            if (set.contains(node)) return;

            set.insert(node);
            for (const std::shared_ptr<Node>& input : node->inputs) {
                visit(input.get(), set, list);
            }
            list.push_back(node);
        }

    }

    void Value::backward()
    {
        std::unordered_set<Node*> set {};
        std::vector<Node*> list {};
        visit(ptr.get(), set, list);
        
        // Reset gradients 
        for (auto* node : list) {
            node->gradient = 0;
        } 

        ptr->gradient = 1;
        for (auto* node : std::views::reverse(list) ) {
            passGradient(node);
        }
    }
}
