#pragma once
#include <vector>
#include <map>

#include "perceptron.h"

class NN
{
    // pattern Monoplan
    std::vector<Perceptron> layer;
    int n;

public:
    NN(const int n, const float eta, const double biais, const std::map<std::vector<double>, int>& learn_data)
    {
        // initialize first perceptron
        const auto first = Perceptron(n, eta, biais, learn_data);
        layer.push_back(first);
        this->n = n;
    }


    /**
     *
     * @param max_singular_epochs number of max allowed epochs on a singular perceptron
     * @return the number of perceptrons used in total.
     */
    std::size_t learn(std::size_t max_singular_epochs = 1000);
};
