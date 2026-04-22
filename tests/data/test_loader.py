from pathlib import Path

import pytest

from xape.data.loader import load

FIXTURES = Path(__file__).parent.parent / "fixtures"


@pytest.mark.parametrize("filename", [
    "classification_small.csv",
    "classification_small.json",
])
class TestLoad:
    def test_returns_list_of_dicts(self, filename: str) -> None:
        result = load(FIXTURES / filename)
        assert isinstance(result, list)
        assert all(isinstance(row, dict) for row in result)

    def test_correct_row_count(self, filename: str) -> None:
        result = load(FIXTURES / filename)
        assert len(result) == 10

    def test_each_record_has_required_keys(self, filename: str) -> None:
        result = load(FIXTURES / filename)
        for row in result:
            assert "input" in row
            assert "label" in row

    def test_preserves_first_record_values(self, filename: str) -> None:
        result = load(FIXTURES / filename)
        assert result[0]["input"] == "The movie was absolutely wonderful, I loved every minute of it."
        assert result[0]["label"] == "positive"

    def test_last_record_label_is_negative(self, filename: str) -> None:
        result = load(FIXTURES / filename)
        assert result[-1]["label"] == "negative"

    def test_accepts_str_path(self, filename: str) -> None:
        result = load(str(FIXTURES / filename))
        assert len(result) == 10

    def test_accepts_pathlib_path(self, filename: str) -> None:
        result = load(FIXTURES / filename)
        assert len(result) == 10


class TestOutputConsistency:
    def test_csv_and_json_produce_identical_output(self) -> None:
        csv_result = load(FIXTURES / "classification_small.csv")
        json_result = load(FIXTURES / "classification_small.json")
        assert csv_result == json_result


class TestLoadErrors:
    def test_missing_csv_raises_file_not_found_error(self) -> None:
        with pytest.raises(FileNotFoundError, match="nonexistent.csv"):
            load("nonexistent.csv")

    def test_unsupported_extension_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unsupported file format"):
            load("data.txt")

    def test_unsupported_extension_message_includes_extension(self) -> None:
        with pytest.raises(ValueError, match=r"\.txt"):
            load("data.txt")

    def test_unsupported_extension_checked_before_file_existence(self) -> None:
        with pytest.raises(ValueError, match="Unsupported file format"):
            load("phantom_file.xlsx")

    def test_malformed_json_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{not valid json}")
        with pytest.raises(ValueError, match="malformed"):
            load(bad)

    def test_json_non_list_root_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('{"input": "foo", "label": "bar"}')
        with pytest.raises(ValueError, match="expected a list"):
            load(bad)

    def test_json_list_of_non_dicts_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('["foo", "bar", "baz"]')
        with pytest.raises(ValueError, match="expected a list of objects"):
            load(bad)

    def test_csv_missing_input_column_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.csv"
        bad.write_text("question,label\nfoo,positive\n")
        with pytest.raises(ValueError, match="missing required"):
            load(bad)

    def test_csv_missing_label_column_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.csv"
        bad.write_text("input,answer\nfoo,positive\n")
        with pytest.raises(ValueError, match="missing required"):
            load(bad)

    def test_json_record_missing_input_key_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('[{"question": "foo", "label": "positive"}]')
        with pytest.raises(ValueError, match="missing required"):
            load(bad)

    def test_json_record_missing_label_key_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('[{"input": "foo", "answer": "positive"}]')
        with pytest.raises(ValueError, match="missing required"):
            load(bad)

    def test_empty_json_array_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "empty.json"
        bad.write_text("[]")
        with pytest.raises(ValueError, match="empty"):
            load(bad)

    def test_csv_headers_only_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "empty.csv"
        bad.write_text("input,label\n")
        with pytest.raises(ValueError, match="empty"):
            load(bad)
