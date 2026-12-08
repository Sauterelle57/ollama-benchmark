INSERT INTO customers (id, name) VALUES
    (1, 'Alice'),
    (2, 'Bob'),
    (3, 'Charlie'),
    (4, 'Diana'),
    (5, 'Eve');

INSERT INTO orders (id, customer_id, total) VALUES
    (1, 1, 45.50),
    (2, 1, 30.00),
    (3, 1, 15.00),
    (4, 2, 80.00),
    (5, 3, 25.00),
    (6, 3, 60.00),
    (7, 5, 12.00);