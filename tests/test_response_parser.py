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


def test_parse_files_valid_json():
    response = """{
        "src/solution.ts": "export const add = (a: number, b: number) => a + b;"
    }"""

    result = ResponseParser.parse_files(
        response,
        allowed_files=["src/solution.ts"],
    )

    assert result == {
        "src/solution.ts": "export const add = (a: number, b: number) => a + b;"
    }


def test_parse_files_markdown_block():
    response = """```json
{
    "src/solution.ts": "export const add = (a: number, b: number) => a + b;"
}
```"""

    result = ResponseParser.parse_files(
        response,
        allowed_files=["src/solution.ts"],
    )

    assert "src/solution.ts" in result


def test_parse_files_rejects_invalid_json():
    with pytest.raises(ValueError, match="Invalid JSON"):
        ResponseParser.parse_files(
            '{"src/solution.ts": ',
            allowed_files=["src/solution.ts"],
        )


def test_parse_files_rejects_unexpected_files():
    response = '{"src/solution.ts": "code", "package.json": "malicious"}'

    with pytest.raises(ValueError, match="Unexpected generated files"):
        ResponseParser.parse_files(
            response,
            allowed_files=["src/solution.ts"],
        )


def test_parse_files_rejects_missing_files():
    response = '{"src/solution.ts": "code"}'

    with pytest.raises(ValueError, match="Missing generated files"):
        ResponseParser.parse_files(
            response,
            allowed_files=["src/solution.ts", "src/helper.ts"],
        )


def test_parse_files_rejects_non_string_content():
    response = '{"src/solution.ts": 123}'

    with pytest.raises(ValueError, match="string path to string content"):
        ResponseParser.parse_files(
            response,
            allowed_files=["src/solution.ts"],
        )


def test_parse_files_rejects_empty_response():
    with pytest.raises(ValueError):
        ResponseParser.parse_files(
            "",
            allowed_files=["src/solution.ts"],
        )


@pytest.mark.parametrize(
    "path",
    [
        "../solution.ts",
        "src/../../solution.ts",
        "/tmp/solution.ts",
    ],
)
def test_parse_files_rejects_unsafe_paths(path):
    response = f'{{"{path}": "code"}}'

    with pytest.raises(ValueError, match="Invalid generated file path"):
        ResponseParser.parse_files(
            response,
            allowed_files=[path],
        )