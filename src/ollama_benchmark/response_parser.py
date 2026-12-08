"""Parse and normalize model responses."""


class ResponseParser:
    """Normalize model responses before evaluation."""

    @staticmethod
    def parse_sql(response: str) -> str:
        """Extract SQL from a model response."""

        response = response.strip()

        if not response:
            raise ValueError("Model response cannot be empty.")

        if response.startswith("```") and response.endswith("```"):
            lines = response.splitlines()

            if len(lines) < 3:
                raise ValueError("Invalid Markdown code block.")

            response = "\n".join(lines[1:-1])

        response = response.strip()

        if not response:
            raise ValueError("No SQL query found in model response.")

        return response


    @staticmethod
    def parse_code(response: str) -> str:
        """Extract code from a Markdown code block."""

        response = response.strip()

        if not response:
            raise ValueError("Model response cannot be empty.")

        if response.startswith("```") and response.endswith("```"):
            lines = response.splitlines()
            response = "\n".join(lines[1:-1])

        response = response.strip()

        if not response:
            raise ValueError("No code found in model response.")

        return response
