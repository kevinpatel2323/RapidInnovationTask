# Python Best Practices

## Code Style and Formatting

### PEP 8 Guidelines
Python Enhancement Proposal 8 (PEP 8) is the style guide for Python code. Key recommendations include:
- Use 4 spaces per indentation level
- Limit lines to 79 characters
- Use blank lines to separate functions and classes
- Use docstrings for all public modules, functions, classes, and methods

### Type Hints
Modern Python (3.5+) supports type hints, which improve code readability and enable better tooling support:

```python
def calculate_area(radius: float) -> float:
    """Calculate the area of a circle."""
    return 3.14159 * radius ** 2
```

## Error Handling

### Use Specific Exceptions
Catch specific exceptions rather than using bare except clauses:

```python
try:
    value = dictionary[key]
except KeyError:
    value = default_value
```

### Context Managers
Use context managers for resource management:

```python
with open('file.txt', 'r') as f:
    content = f.read()
```

## Performance Optimization

### List Comprehensions
List comprehensions are faster and more readable than traditional loops:

```python
# Good
squares = [x**2 for x in range(10)]

# Less efficient
squares = []
for x in range(10):
    squares.append(x**2)
```

### Use Built-in Functions
Built-in functions are implemented in C and are generally faster:
- `sum()` instead of manual addition
- `any()` and `all()` for boolean checks
- `enumerate()` for index tracking

## Testing

### Unit Testing
Write unit tests using the unittest or pytest framework:

```python
def test_calculate_area():
    assert calculate_area(1) == 3.14159
    assert calculate_area(0) == 0
```

### Test Coverage
Aim for high test coverage but focus on critical paths and edge cases.

## Documentation

### Docstrings
Use clear, concise docstrings following PEP 257:

```python
def function_name(param1: str, param2: int) -> bool:
    """
    Brief description of function.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
    """
```
