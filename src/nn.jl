module nn
export MLP, parameters

using ..base

# NN.jl - defines neural network data structures,
# 	Neuron - defines a neuron and it's activation function, weights and biases are composed by Values for traceability

mutable struct Neuron
    num_inputs::Integer
    w::Vector
    b::Value
end

function Neuron(num_inputs)
    w = [Value(rand() * 2 - 1) for _ in 1:num_inputs]
    b = Value(rand() * 2 - 1)
    out = Neuron(num_inputs, w,b)
end

function(n::Neuron)(x)
    act = n.b
    for (wi, xi) in zip(n.w, x)
        act += (wi * xi)
    end
    out = tanh(act)
end

function parameters(n::Neuron)
    return [n.w; n.b]
end

# 	Layer - defines a layer of neurons based on number of inputs and outputs

mutable struct Layer
    n_inputs::Integer
    n_outputs::Integer
    neurons::Vector
end

function Layer(n_inputs, n_outputs)
    neurons = [Neuron(n_inputs) for _ in 1:n_outputs]
    return Layer(n_inputs, n_outputs, neurons)
end

function(l::Layer)(x)
    outs = [n(x) for n in l.neurons]
    return outs
end

function parameters(l::Layer)
    params = []
    for neuron in l.neurons
        ps = parameters(neuron)
        append!(params, ps)
    end
    params
end

# 	MLP - defines a multi-layer perceptron network composed of layers of neurons

mutable struct MLP
    n_inputs::Integer
    n_outputs::Vector
    layers::Vector
end

function MLP(n_inputs, n_outputs)
    sz = [n_inputs; n_outputs]
    layers =  [Layer(sz[i], sz[i+1]) for i in 1:length(n_outputs)]
    return MLP(n_inputs, n_outputs, layers)
end

function(m::MLP)(x)
    for layer in m.layers
        x = layer(x)
    end
    if length(m.layers[end].neurons) == 1
        return x[1]
    else
        return x
    end
end

function parameters(m::MLP)
    params = []
    for layer in m.layers
        ps = parameters(layer)
        append!(params, ps)
    end
    params
end

end
