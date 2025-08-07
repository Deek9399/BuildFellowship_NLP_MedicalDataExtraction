# MedicalExtractionFlow.py
from metaflow import FlowSpec, step, Parameter, batch
import pandas as pd
import re
import openai
from pathlib import Path

# ← Make sure you’ve set your OPENAI_API_KEY in env before running:
#    export OPENAI_API_KEY="your_key_here"

class MedicalExtractionFlow(FlowSpec):
    """
    Metaflow pipeline for extracting:
      findings, clinicaldata, ExamName, impression
    from radiology reports, and evaluating accuracy.
    """

    data_path = Parameter(
        'data-path',
        help='Path to your CSV file of reports',
        default='open_ave_data.csv'
    )
    openai_model = Parameter(
        'model',
        help='OpenAI model to use for extraction',
        default='gpt-4'
    )

    @step
    def start(self):
        """Load raw CSV into records, drop any empty rows."""
        df = pd.read_csv(self.data_path)
        df = df.dropna(subset=['ReportText']).reset_index(drop=True)
        # Rename for convenience
        df = df.rename(columns={
            'ReportText': 'report_text',
            'findings': 'gold_findings',
            'clinicaldata': 'gold_clinicaldata',
            'ExamName': 'gold_ExamName',
            'impression': 'gold_impression'
        })
        self.df = df
        self.reports = df.to_dict(orient='records')
        self.next(self.preprocess)

    @step
    def preprocess(self):
        """
        - Strip prefixes like 'FINDINGS:'
        - Normalize whitespace & case
        """
        cleaned = []
        prefix_pattern = re.compile(r'^(FINDINGS:|Findings:|CLINICAL HISTORY:|History:|EXAM:|Exam:|IMPRESSION:|Impression:)\s*', re.IGNORECASE)
        for rec in self.reports:
            # Clean the report text
            txt = rec['report_text']
            txt = re.sub(r'\s+', ' ', txt).strip()
            rec['clean_text'] = txt

            # Clean each gold field
            for fld in ['gold_findings','gold_clinicaldata','gold_ExamName','gold_impression']:
                val = rec.get(fld, '') or ''
                val = val.strip()
                val = prefix_pattern.sub('', val)
                val = re.sub(r'\s+', ' ', val).strip()
                rec[f'clean_{fld}'] = val.lower()  # lowercase for matching
            cleaned.append(rec)

        self.reports = cleaned
        self.next(self.explore)

    @step
    def explore(self):
        """Compute basic EDA stats: token counts & missingness."""
        stats = []
        for rec in self.reports:
            tokens = rec['clean_text'].split()
            stats.append({
                'report_id': rec['Unnamed: 0'],
                'token_count': len(tokens),
                'has_findings': bool(rec['clean_gold_findings']),
                'has_clinicaldata': bool(rec['clean_gold_clinicaldata']),
                'has_ExamName': bool(rec['clean_gold_ExamName']),
                'has_impression': bool(rec['clean_gold_impression']),
            })
        df_stats = pd.DataFrame(stats)
        df_stats.to_csv('eda_stats.csv', index=False)
        self.next(self.extract)

    @batch(cpu=2, memory=8000)
    @step
    def extract(self):
        """
        Send each report_text to the LLM and parse out the 4 fields.
        We’ll prompt the model to return JSON only.
        """
        openai.api_key = openai.api_key or None  # from ENV

        def call_model(text: str) -> dict:
            prompt = f"""
Extract the following fields from the report delimited by triple backticks.
Return a JSON object with keys: findings, clinicaldata, ExamName, impression.

```{text}```
"""
            resp = openai.ChatCompletion.create(
                model=self.openai_model,
                messages=[{"role":"system","content":"You are a JSON extractor for medical reports."},
                          {"role":"user","content":prompt}],
                temperature=0
            )
            content = resp.choices[0].message.content
            try:
                return pd.json.loads(content)
            except Exception:
                # fallback empty
                return {"findings":"","clinicaldata":"","ExamName":"","impression":""}

        results = []
        for rec in self.reports:
            extracted = call_model(rec['clean_text'])
            results.append({
                'report_id': rec['Unnamed: 0'],
                'pred_findings': extracted.get('findings','').lower().strip(),
                'pred_clinicaldata': extracted.get('clinicaldata','').lower().strip(),
                'pred_ExamName': extracted.get('ExamName','').lower().strip(),
                'pred_impression': extracted.get('impression','').lower().strip(),
                'gold_findings': rec['clean_gold_findings'],
                'gold_clinicaldata': rec['clean_gold_clinicaldata'],
                'gold_ExamName': rec['clean_gold_ExamName'],
                'gold_impression': rec['clean_gold_impression']
            })
        self.extractions = results
        self.next(self.evaluate)

    @step
    def evaluate(self):
        """
        Compute exact-match accuracy per field and overall.
        """
        evals = []
        for ext in self.extractions:
            scores = {}
            for fld in ['findings','clinicaldata','ExamName','impression']:
                pred = ext[f'pred_{fld}']
                gold = ext[f'gold_{fld}']
                scores[f'{fld}_em'] = int(pred == gold)
            # overall EM if all four match
            scores['overall_em'] = int(all(scores[f'{f}_em'] for f in ['findings','clinicaldata','ExamName','impression']))
            scores['report_id'] = ext['report_id']
            evals.append(scores)
        pd.DataFrame(evals).to_csv('evaluation_metrics.csv', index=False)
        self.next(self.save)

    @step
    def save(self):
        """
        Persist full extraction results + metrics.
        """
        df_ext = pd.DataFrame(self.extractions)
        df_ext.to_csv('all_extractions.csv', index=False)
        print("Artifacts written:")
        print(" - eda_stats.csv")
        print(" - all_extractions.csv")
        print(" - evaluation_metrics.csv")
        self.next(self.end)

    @step
    def end(self):
        print("MedicalExtractionFlow completed successfully!")

if __name__ == '__main__':
    MedicalExtractionFlow()
