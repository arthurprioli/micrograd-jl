# micrograd-jl
Implementation of Kaparthy's micrograd library in Julia, a small exercise for learning the Julia programming language

## Architectural division

### 1. base.jl
    - Contains all Value and backward related implementation, calculates the derivatives of a value node in the DAG based on it's children
    - DAG display function in order to write images and displaying them

### 2. nn.jl
    - Implements a Neuron, with weights and biases composed by Values
    - Implements a Layer composed of neurons
    - Implements a MLP composed of multiple layers

### 3. Main.jl
    - Implements a simple example of demonstration of training of the Neural Net
