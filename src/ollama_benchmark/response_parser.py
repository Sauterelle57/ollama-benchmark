"""Parse and normalize model responses."""

from pathlib import PurePosixPath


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

    @staticmethod
    def parse_files(response: str, allowed_files: list[str]) -> dict[str, str]:
        """Extract generated files from a JSON response."""

        import json

        response = response.strip()

        if not response:
            raise ValueError("Model response cannot be empty.")

        if response.startswith("```"):
            lines = response.splitlines()

            if len(lines) < 3 or not lines[-1].strip().startswith("```"):
                raise ValueError("Invalid Markdown JSON block.")

            response = "\n".join(lines[1:-1]).strip()

        try:
            files = json.loads(response)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON file response: {error}"
            ) from error

        if not isinstance(files, dict) or not files:
            raise ValueError(
                "Response must be a non-empty JSON object."
            )

        if not all(
            isinstance(path, str) and isinstance(content, str)
            for path, content in files.items()
        ):
            raise ValueError(
                "Each file must map a string path to string content."
            )

        for path in files:
            file_path = PurePosixPath(path)

            if (
                file_path.is_absolute()
                or ".." in file_path.parts
                or not file_path.parts
            ):
                raise ValueError(
                    f"Invalid generated file path: {path}"
                )

        allowed = set(allowed_files)
        received = set(files)

        unexpected = received - allowed

        if unexpected:
            raise ValueError(
                f"Unexpected generated files: {sorted(unexpected)}"
            )

        missing = allowed - received

        if missing:
            raise ValueError(
                f"Missing generated files: {sorted(missing)}"
            )

        return files