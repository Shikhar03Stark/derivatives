# derivatives

A lightweight **C++23 reverse-mode automatic differentiation** engine built from scratch.

`derivatives` lets you write ordinary C++ arithmetic expressions over scalar `Value` objects, dynamically records the computation graph (DAG), and computes exact partial derivatives with respect to all tracked inputs in a single backward pass.

---

## Quick Example

```cpp
#include <print>
#include <derivatives/derivatives.hpp>

namespace d = derivatives;

int main() {
    // Pass `true` to enable gradient tracking (constants default to `false`)
    auto a = d::Value{2.0, true};
    auto b = d::Value{5.0, true};

    // Build a computation graph with standard C++ operators
    auto y = a * b + a + b;  // 2*5 + 2 + 5 = 17

    // Run reverse-mode autodiff
    y.backward();

    std::println("y  = {}", y.data()); // 17
    std::println("da = {}", a.grad()); // ∂y/∂a = b + 1 = 6
    std::println("db = {}", b.grad()); // ∂y/∂b = a + 1 = 3

    // Zero gradients across the graph before reusing variables
    y.reset();
}
```

Implicit conversion from numeric literals (`4.0 / a`, `a + 1`, `a.pow(2)`) works automatically via non-member `friend` operators, with scalar literals defaulting to `track = false`.

---

## How It Works

Each `Value` is a lightweight handle around a `std::shared_ptr<Node>`. Every arithmetic operation creates a new `Node` linking back to its operands (`lhs`, `rhs`) and attaches a stateless **function-pointer backward strategy** (`void (*)(const Node&)`) — avoiding `std::function` heap allocations and central `switch` dispatch.

For `y = a * b + a + b` at `a = 2, b = 5`:

```mermaid
flowchart BT
    a["a = 2 | grad = 5 + 1 = 6"]
    b["b = 5 | grad = 2 + 1 = 3"]
    mul["a * b = 10 | grad = 1"]
    add1["(a * b) + a = 12 | grad = 1"]
    y["y = 17 | grad = 1 (seed)"]

    a --> mul
    b --> mul
    mul --> add1
    a --> add1
    add1 --> y
    b --> y
```

Calling `y.backward()`:
1. **Topological sort**: runs a post-order DFS over tracked nodes (with a `visited` set so diamond graphs stay $O(V + E)$).
2. **Seed the output**: sets $\frac{\partial y}{\partial y} = 1.0$.
3. **Reverse pass**: walks the sorted nodes in reverse and accumulates (`+=`) each node's local derivative contribution into its inputs' gradients via the multivariable chain rule:

$$\frac{\partial y}{\partial u} = \sum_{v \in \text{consumers}(u)} \frac{\partial y}{\partial v} \cdot \frac{\partial v}{\partial u}$$

---

## Supported Operations

| Operation | Expression | $\frac{\partial y}{\partial a}$ | $\frac{\partial y}{\partial b}$ |
|---|---|---|---|
| Addition | `a + b` | $1$ | $1$ |
| Subtraction | `a - b` | $1$ | $-1$ |
| Negation | `-a` | $-1$ | — |
| Multiplication | `a * b` | $b$ | $a$ |
| Division | `a / b` | $\frac{1}{b}$ | $-\frac{a}{b^2}$ |
| Exponentiation | `a.pow(b)` / `a ^ b` | $b \cdot a^{b-1}$ | $a^b \ln(a)$ |

> **Note on `operator^`**: In C++, `^` has bitwise-XOR precedence (lower than `+` and `*`). Prefer `a.pow(b)` or parenthesize `(a ^ b)` inside compound expressions.

---

## Project Structure

```text
.
├── include/derivatives/
│   └── derivatives.hpp        # Public Value API
├── src/
│   └── derivatives.cpp        # Operators, backprop, and graph reset
├── playground/
│   └── main.cpp               # Scratchpad executable
├── tests/
│   └── test_derivatives.cpp   # GoogleTest suite
└── xmake.lua                  # Build config (3 targets: derivatives, playground, tests)
```

---

## Building & Running

### Prerequisites
- A C++23 compiler (Clang / GCC / MSVC)
- [xmake](https://xmake.io/)

### Commands

```sh
# Build the static library and playground
xmake

# Build only the static library
xmake build derivatives

# Run the playground binary
xmake run playground

# Build and run the GoogleTest suite
xmake test
```

### Build Modes
Debug mode automatically enables AddressSanitizer and UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`), and `compile_commands.json` is auto-generated in `build/` on every build for `clangd`.

```sh
xmake f -m debug     # Debug + ASan + UBSan
xmake f -m release   # Optimized release build
```
