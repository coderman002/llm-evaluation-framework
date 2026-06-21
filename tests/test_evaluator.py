import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest
from evaluator import LLMEvaluator
import config

@pytest.fixture
def mock_dependencies(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "mock-key")
    
    # Mock Ragas evaluate response
    mock_result = MagicMock()
    mock_df = pd.DataFrame({
        "question": ["What is LangGraph?"],
        "answer": ["Agent framework."],
        "contexts": [["LangGraph is an agentic framework."]],
        "faithfulness": [0.95],
        "answer_relevancy": [0.90],
        "context_precision": [0.85]
    })
    mock_result.to_pandas.return_value = mock_df
    
    with patch("evaluator.evaluate", return_value=mock_result):
        yield mock_result

def test_evaluator_validation_failure(mock_dependencies):
    # Create CSV missing 'contexts' column
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w+", delete=False, encoding="utf-8") as temp_file:
        temp_path = temp_file.name
        df = pd.DataFrame({
            "question": ["Is python great?"],
            "answer": ["Yes."]
        })
        df.to_csv(temp_path, index=False)
        
    try:
        evaluator = LLMEvaluator()
        with pytest.raises(ValueError, match="Missing required dataset column"):
            evaluator.evaluate_dataset(temp_path)
    finally:
        if Path(temp_path).exists():
            Path(temp_path).unlink()

def test_evaluator_success(mock_dependencies, monkeypatch):
    # Setup temporary results directory
    with tempfile.TemporaryDirectory() as temp_dir:
        monkeypatch.setattr(config, "RESULTS_DIR", Path(temp_dir))
        
        # Create valid CSV
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w+", delete=False, encoding="utf-8") as temp_file:
            df = pd.DataFrame({
                "question": ["What is LangGraph?"],
                "answer": ["Agent framework."],
                "contexts": ['["LangGraph is an agentic framework."]']
            })
            df.to_csv(temp_file, index=False)
            temp_path = temp_file.name
            
        try:
            evaluator = LLMEvaluator()
            result_df = evaluator.evaluate_dataset(temp_path)
            
            # Verify result matches mock output
            assert "faithfulness" in result_df.columns
            assert result_df.loc[0, "faithfulness"] == 0.95
            
            # Verify result file saved in temp results directory
            files = list(Path(temp_dir).glob("eval_report_*.csv"))
            assert len(files) == 1
        finally:
            if Path(temp_path).exists():
                Path(temp_path).unlink()
