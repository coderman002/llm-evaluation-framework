import os
import json
import uuid
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics.collections import faithfulness, answer_relevancy, context_recall, context_precision
import config

class LLMEvaluator:
    def __init__(self):
        config.validate_config()
        # Set OpenAI API Key for Ragas client
        os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY
        
    def evaluate_dataset(self, data_path: str) -> pd.DataFrame:
        """
        Loads dataset from CSV, executes Ragas evaluations,
        saves the output scores to the results folder, and returns the dataframe.
        """
        df = pd.read_csv(data_path)
        
        # Verify required columns: question, answer, contexts.
        required_cols = ["question", "answer", "contexts"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required dataset column: {col}")
                
        # Format contexts as list of strings
        if isinstance(df["contexts"].iloc[0], str):
            def parse_context(val):
                if not isinstance(val, str):
                    return []
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, list):
                        return parsed
                except Exception:
                    pass
                return [val]
            df["contexts"] = df["contexts"].apply(parse_context)
            
        # Ground truth is optional but required for context_recall
        metrics = [faithfulness, answer_relevancy, context_precision]
        if "ground_truth" in df.columns:
            metrics.append(context_recall)
            
        # Convert to HuggingFace dataset format required by Ragas
        eval_dataset = Dataset.from_pandas(df)
        
        # Run Ragas evaluation
        result = evaluate(
            eval_dataset,
            metrics=metrics
        )
        
        # Convert result to DataFrame
        result_df = result.to_pandas()
        
        # Save results
        output_file = config.RESULTS_DIR / f"eval_report_{uuid.uuid4().hex[:8]}.csv"
        result_df.to_csv(output_file, index=False)
        
        return result_df
