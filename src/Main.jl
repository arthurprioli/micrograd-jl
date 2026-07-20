include("./base.jl")
include("./nn.jl")

using .base
using .nn

n = MLP(3, [4, 4, 1])

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]

ys = [1.0, -1.0, -1.0, 1.0] # targets

ypred = [n(x) for x in xs]
println("Predicted ys = $ypred")

println("==============TRAINING THE NETWORK===============")
for k in 1:20
    #foward pass
    local yp = [n(x) for x in xs]
    loss = sum([(yout - ygt)^2 for (ygt, yout) in zip(ys, yp)]) # measures the performance of the neural net

    for p in parameters(n)
        p.grad = 0.0
    end

    #backward pass
    backward(loss)

    # update
    for p in parameters(n)
        p.data += -0.05 * p.grad
    end

    println("$k ---- $(loss.data) ------ $(yp)")
end