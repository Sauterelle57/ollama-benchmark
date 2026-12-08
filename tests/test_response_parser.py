import pytest

from ollama_benchmark.response_parser import ResponseParser


def test_parse_plain_sql():
    response = "SELECT * FROM customers;"

    result = ResponseParser.parse_sql(response)

    assert result == "SELECT * FROM customers;"


def test_parse_sql_markdown_block():
    response = """```sql
SELECT * FROM customers;
```"""

    result = ResponseParser.parse_sql(response)

    assert result == "SELECT * FROM customers;"


def test_parse_generic_markdown_block():
    response = """```
SELECT * FROM customers;
```"""

    result = ResponseParser.parse_sql(response)

    assert result == "SELECT * FROM customers;"


def test_parse_sql_preserves_formatting():
    response = """```sql
SELECT
    name,
    COUNT(*) AS order_count
FROM customers
GROUP BY name;
```"""

    result = ResponseParser.parse_sql(response)

    assert result == """SELECT
    name,
    COUNT(*) AS order_count
FROM customers
GROUP BY name;"""


def test_parse_empty_response():
    with pytest.raises(ValueError):
        ResponseParser.parse_sql("")


def test_parse_empty_markdown_block():
    with pytest.raises(ValueError):
        ResponseParser.parse_sql("```sql\n```")