#include <fluxion/value.h>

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

    void Value::backward()
    {
        ptr->gradient = 1;
        if (ptr->operation == Operation::add) {
            // input[0] grad += c's gradient
            ptr->inputs[0]->gradient += ptr->gradient;
            ptr->inputs[1]->gradient += ptr->gradient;

        }  
        
        else if (ptr->operation == Operation::mult) {
            // input[0] grad += c gradient * value input[1]
            ptr->inputs[0]->gradient += ptr->gradient * ptr->inputs[1]->value;
            ptr->inputs[1]->gradient += ptr->gradient * ptr->inputs[0]->value;
        }
    }
}
