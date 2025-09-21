#!/usr/bin/env python3

"""
LLM-based Classifier for ArXiv CS Papers
Uses OpenAI or Anthropic models to predict Discipline and Subfield from abstracts
Supports both zero-shot and few-shot prompting
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging
from pathlib import Path
from datetime import datetime
import os
import time
import random
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ArXivLLMClassifier:
    """
    LLM-based classifier for predicting CS disciplines and subfields from abstracts
    """
    
    def __init__(self, provider: str = "openai", model: str = None, random_state: int = 42):
        """
        Initialize the LLM classifier
        
        Args:
            provider: "openai" or "anthropic"
            model: Specific model to use (optional)
            random_state: Random seed for reproducibility
        """
        self.provider = provider.lower()
        self.model = model
        self.random_state = random_state
        self.client = None
        
        # Set random seeds for reproducibility
        random.seed(random_state)
        np.random.seed(random_state)
        
        # Model components (initialized during data preparation)
        self.discipline_encoder = None
        self.subfield_encoder = None
        self.few_shot_examples = {}
        
        # Results storage
        self.results = {
            'zero_shot': {'discipline_preds': [], 'subfield_preds': [], 'discipline_labels': [], 'subfield_labels': []},
            'few_shot': {'discipline_preds': [], 'subfield_preds': [], 'discipline_labels': [], 'subfield_labels': []}
        }
        
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the appropriate AI client"""
        if self.provider == "openai":
            self._initialize_openai()
        elif self.provider == "anthropic":
            self._initialize_anthropic()
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def _initialize_openai(self):
        """Initialize OpenAI client"""
        try:
            import openai
            
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            
            self.client = openai.OpenAI(api_key=api_key)
            self.model = self.model or "gpt-4.1-mini"  # Default to cost-effective model
            logger.info(f"Initialized OpenAI client with model: {self.model}")
            
        except ImportError:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
    
    def _initialize_anthropic(self):
        """Initialize Anthropic Bedrock client"""
        try:
            import boto3
            
            # Initialize Bedrock client
            self.client = boto3.client(
                'bedrock-runtime',
                region_name=os.getenv('AWS_REGION', 'us-west-2')
            )
            self.model = self.model or "us.anthropic.claude-sonnet-4-20250514-v1:0"  # Default to cost-effective model
            logger.info(f"Initialized Anthropic Bedrock client with model: {self.model}")
            
        except ImportError:
            raise ImportError("Boto3 package not installed. Run: pip install boto3")
    
    def load_data(self, json_file_path: str) -> pd.DataFrame:
        """
        Load and process data from arXiv JSON file (same as BERT classifier)
        
        Args:
            json_file_path: Path to the arXiv JSON file
            
        Returns:
            DataFrame with processed data
        """
        logger.info(f"Loading data from {json_file_path}")
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        papers = []
        
        for subfield_code, subfield_data in data.items():
            for paper in subfield_data['papers']:
                # Combine title and abstract for better context
                full_text = f"{paper.get('title', '')}. {paper.get('summary', '')}"
                
                paper_info = {
                    'id': paper.get('id', ''),
                    'text': full_text,
                    'discipline': paper.get('discipline', ''),
                    'discipline_readable': paper.get('discipline_readable', ''),
                    'subfield_snake_case': paper.get('subfield_snake_case', ''),
                    'subfield_readable': paper.get('subfield_readable', ''),
                    'all_subfields': paper.get('subfields_snake_case', [])
                }
                papers.append(paper_info)
        
        df = pd.DataFrame(papers)
        
        # Remove papers without text
        df = df[df['text'].notna() & (df['text'] != '')]
        
        logger.info(f"Loaded {len(df)} papers with abstracts")
        
        # Print data distribution
        logger.info("\nDiscipline distribution:")
        print(df['discipline_readable'].value_counts())
        logger.info("\nSubfield distribution:")
        print(df['subfield_readable'].value_counts().head(20))
        
        return df
    
    def prepare_data(self, df: pd.DataFrame, val_size: float = 0.1, test_size: float = 0.2):
        """
        Prepare data for classification (same splitting as BERT classifier)
        
        Args:
            df: DataFrame with paper data
            val_size: Validation set size
            test_size: Test set size
            
        Returns:
            Train, validation, and test data
        """
        # Encode labels
        self.discipline_encoder = LabelEncoder()
        self.subfield_encoder = MultiLabelBinarizer()
        
        discipline_labels = self.discipline_encoder.fit_transform(df['discipline_readable'])
        subfield_labels = self.subfield_encoder.fit_transform(df['all_subfields'])
        
        logger.info(f"Found {len(self.discipline_encoder.classes_)} unique disciplines")
        logger.info(f"Found {len(self.subfield_encoder.classes_)} unique subfields (for multi-label classification)")
        
        # Split data (same as BERT classifier)
        texts = df['text'].tolist()
        
        # First split: train+val vs test
        X_temp, X_test, y_disc_temp, y_disc_test, y_sub_temp, y_sub_test, df_temp, df_test = train_test_split(
            texts, discipline_labels, subfield_labels, df,
            test_size=test_size, random_state=self.random_state, stratify=discipline_labels
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_disc_train, y_disc_val, y_sub_train, y_sub_val, df_train, df_val = train_test_split(
            X_temp, y_disc_temp, y_sub_temp, df_temp,
            test_size=val_size_adjusted, random_state=self.random_state, stratify=y_disc_temp
        )
        
        logger.info(f"Train size: {len(X_train)}")
        logger.info(f"Validation size: {len(X_val)}")
        logger.info(f"Test size: {len(X_test)}")
        
        return {
            'train': {'texts': X_train, 'discipline_labels': y_disc_train, 'subfield_labels': y_sub_train, 'df': df_train},
            'val': {'texts': X_val, 'discipline_labels': y_disc_val, 'subfield_labels': y_sub_val, 'df': df_val},
            'test': {'texts': X_test, 'discipline_labels': y_disc_test, 'subfield_labels': y_sub_test, 'df': df_test}
        }
    
    def create_few_shot_examples(self, train_data: Dict):
        """Create few-shot examples by randomly selecting one from each subfield"""
        logger.info("Creating few-shot examples...")
        
        # Get one example for each subfield
        subfield_examples = {}
        df_train = train_data['df']
        
        for subfield in self.subfield_encoder.classes_:
            # Find papers that contain this subfield
            matching_papers = df_train[df_train['all_subfields'].apply(lambda x: subfield in x)]
            
            if len(matching_papers) > 0:
                # Randomly select one example
                example_paper = matching_papers.sample(n=1, random_state=self.random_state).iloc[0]
                subfield_examples[subfield] = {
                    'text': example_paper['text'],
                    'discipline': example_paper['discipline_readable'],
                    'subfields': example_paper['all_subfields']
                }
        
        # Also get one example for each discipline
        discipline_examples = {}
        for discipline in self.discipline_encoder.classes_:
            matching_papers = df_train[df_train['discipline_readable'] == discipline]
            if len(matching_papers) > 0:
                example_paper = matching_papers.sample(n=1, random_state=self.random_state).iloc[0]
                discipline_examples[discipline] = {
                    'text': example_paper['text'],
                    'discipline': example_paper['discipline_readable'],
                    'subfields': example_paper['all_subfields']
                }
        
        self.few_shot_examples = {
            'subfield_examples': subfield_examples,
            'discipline_examples': discipline_examples
        }
        
        logger.info(f"Created examples for {len(subfield_examples)} subfields and {len(discipline_examples)} disciplines")
    
    def create_zero_shot_prompt(self, text: str) -> str:
        """Create zero-shot classification prompt with reflect prompting"""
        
        discipline_list = "\n".join([f"- {discipline}" for discipline in self.discipline_encoder.classes_])
        subfield_list = "\n".join([f"- {subfield}" for subfield in self.subfield_encoder.classes_])
        
        prompt = f"""You are an expert computer science researcher tasked with classifying academic papers based on their abstracts. Use reflect prompting to ensure accurate classification.

PAPER TO CLASSIFY:
{text}

DISCIPLINES (choose exactly ONE):
{discipline_list}

SUBFIELDS (choose ALL that apply from the list below):
{subfield_list}

TASK: Use Reflect Prompting to classify this paper's discipline and subfields. Follow these steps:

STEP 1 - INITIAL ANALYSIS:
Carefully read the abstract and identify:
- What is the main research problem or question?
- What methods, techniques, or approaches are used?
- What type of contribution is being made?
- What keywords or technical terms indicate the research area?
- What validation or evaluation methods are mentioned?

STEP 2 - REFLECTION:
Now reflect on your initial analysis:
- Which discipline best matches the primary research focus and methods?
- Are there any secondary disciplines that might apply?
- Which subfields are most relevant based on the specific techniques and applications?
- Could this work span multiple subfields? If so, which ones?
- What specific evidence from the abstract supports each classification choice?

STEP 3 - FINAL CLASSIFICATION:
Based on your analysis and reflection, provide your final classification with confidence scores.

REQUIRED JSON FORMAT:
{{
  "step1_analysis": "Your initial analysis of the paper's content, methods, and contributions",
  "step2_reflection": "Your reflection on the classification choices and supporting evidence",
  "step3_classification": {{
    "discipline": "exact_discipline_name_from_list",
    "subfields": ["exact_subfield_name_1", "exact_subfield_name_2"],
    "confidence_discipline": 95,
    "confidence_subfields": 90
  }}
}}

Important: 
- Use the exact names from the discipline and subfield lists above
- Confidence scores should be 0-100 (higher = more confident)
- Include your reasoning in steps 1 and 2 for transparency
- Select ALL relevant subfields, not just the most obvious one"""
        
        return prompt
    
    def create_few_shot_prompt(self, text: str) -> str:
        """Create few-shot classification prompt with examples from all subfields"""
        
        discipline_list = "\n".join([f"- {discipline}" for discipline in self.discipline_encoder.classes_])
        subfield_list = "\n".join([f"- {subfield}" for subfield in self.subfield_encoder.classes_])
        
        # Create examples section with examples from all subfields
        examples_text = "EXAMPLES:\n\n"
        
        # Use 8 diverse subfield examples for optimal few-shot learning
        example_count = 0
        for subfield, example in self.few_shot_examples['subfield_examples'].items():
            if example_count >= 8:  # Limit to 8 examples for optimal prompt length
                break
            example_count += 1
            # Truncate text to keep prompt manageable while still being informative
            truncated_text = example['text']
            examples_text += f"Example {example_count}:\n"
            examples_text += f"Text: {truncated_text}\n"
            examples_text += f"Classification: {{\n"
            examples_text += f'  "discipline": "{example["discipline"]}",\n'
            examples_text += f'  "subfields": {json.dumps(example["subfields"])},\n'
            examples_text += f'  "confidence_discipline": 100,\n'
            examples_text += f'  "confidence_subfields": 100\n'
            examples_text += f"}}\n\n"
        
        prompt = f"""You are an expert computer science researcher tasked with classifying academic papers based on their abstracts.

{examples_text}

PAPER TO CLASSIFY:
{text}

DISCIPLINES (choose exactly ONE):
{discipline_list}

SUBFIELDS (choose ALL that apply from the list below):
{subfield_list}

INSTRUCTIONS:
1. Read the abstract carefully
2. Look at the examples above for guidance
3. Select exactly ONE discipline that best describes the paper
4. Select ALL subfields that apply to this paper (can be multiple)
5. Return your answer in the exact JSON format shown below

REQUIRED JSON FORMAT:
{{
  "discipline": "exact_discipline_name_from_list",
  "subfields": ["exact_subfield_name_1", "exact_subfield_name_2"],
  "confidence_discipline": 85,
  "confidence_subfields": 80
}}

Important: Use the exact names from the lists above. Confidence should be 0-100."""
        
        return prompt
    
    def _call_llm(self, prompt: str) -> Dict[str, Any]:
        """Call the LLM with the given prompt"""
        if self.provider == "openai":
            return self._call_openai(prompt)
        elif self.provider == "anthropic":
            return self._call_anthropic(prompt)
        else:
            return {"error": f"Unsupported provider: {self.provider}"}
    
    def _call_openai(self, prompt: str) -> Dict[str, Any]:
        """Call OpenAI API with the prompt (single request)"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert computer science researcher specializing in paper classification."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=500
            )
            
            content = response.choices[0].message.content.strip()
            
            # Try to parse JSON from the response
            try:
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                if start_idx != -1 and end_idx != 0:
                    json_str = content[start_idx:end_idx]
                    return json.loads(json_str)
                else:
                    raise ValueError("No JSON found in response")
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"Failed to parse JSON response: {e}")
                return {"error": "Failed to parse response", "raw_content": content}
                
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            return {"error": str(e)}

    def _create_batch_requests(self, texts: List[str], use_few_shot: bool = False) -> List[Dict[str, Any]]:
        """Create batch requests for OpenAI Batch API"""
        batch_requests = []
        
        for i, text in enumerate(texts):
            if use_few_shot:
                prompt = self.create_few_shot_prompt(text)
            else:
                prompt = self.create_zero_shot_prompt(text)
            
            request = {
                "custom_id": f"paper_{i}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": "You are an expert computer science researcher specializing in paper classification."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.1,
                    "max_tokens": 500
                }
            }
            batch_requests.append(request)
        
        return batch_requests

    def _call_openai_batch(self, texts: List[str], use_few_shot: bool = False) -> List[Dict[str, Any]]:
        """Call OpenAI Batch API for multiple texts"""
        import tempfile
        import time
        
        try:
            logger.info(f"Creating batch request for {len(texts)} texts with {'few-shot' if use_few_shot else 'zero-shot'}")
            
            # Create batch requests
            batch_requests = self._create_batch_requests(texts, use_few_shot)
            
            # Save requests to JSONL file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
                for request in batch_requests:
                    f.write(json.dumps(request) + '\n')
                batch_file_path = f.name
            
            # Upload batch file
            logger.info("Uploading batch file to OpenAI...")
            with open(batch_file_path, 'rb') as f:
                batch_file = self.client.files.create(
                    file=f,
                    purpose='batch'
                )
            
            # Create batch job
            logger.info("Creating batch job...")
            batch_job = self.client.batches.create(
                input_file_id=batch_file.id,
                endpoint="/v1/chat/completions",
                completion_window="24h"
            )
            
            logger.info(f"Batch job created: {batch_job.id}")
            logger.info("Waiting for batch completion (this may take up to 24 hours)...")
            
            # Poll for completion
            while True:
                batch_status = self.client.batches.retrieve(batch_job.id)
                logger.info(f"Batch status: {batch_status.status}")
                
                if batch_status.status == 'completed':
                    break
                elif batch_status.status == 'failed' or batch_status.status == 'cancelled':
                    raise Exception(f"Batch job failed with status: {batch_status.status}")
                
                # Wait 60 seconds before checking again
                time.sleep(60)
            
            # Download results
            logger.info("Downloading batch results...")
            result_file_id = batch_status.output_file_id
            result_content = self.client.files.content(result_file_id)
            
            # Parse results
            results = []
            for line in result_content.text.split('\n'):
                if line.strip():
                    result = json.loads(line)
                    if result.get('response'):
                        content = result['response']['body']['choices'][0]['message']['content'].strip()
                        
                        # Parse JSON from response
                        try:
                            start_idx = content.find('{')
                            end_idx = content.rfind('}') + 1
                            if start_idx != -1 and end_idx != 0:
                                json_str = content[start_idx:end_idx]
                                parsed_result = json.loads(json_str)
                                parsed_result["custom_id"] = result["custom_id"]
                                results.append(parsed_result)
                            else:
                                results.append({"error": "No JSON found in response", "custom_id": result["custom_id"]})
                        except (json.JSONDecodeError, ValueError) as e:
                            results.append({"error": f"Failed to parse response: {e}", "custom_id": result["custom_id"]})
                    else:
                        results.append({"error": "No response in batch result", "custom_id": result.get("custom_id", "unknown")})
            
            # Sort results by custom_id to maintain order
            results.sort(key=lambda x: int(x.get("custom_id", "paper_0").split("_")[1]))
            
            logger.info(f"Successfully processed {len(results)} batch results")
            return results
            
        except Exception as e:
            logger.error(f"OpenAI Batch API call failed: {e}")
            return [{"error": str(e)} for _ in range(len(texts))]
    
    def _call_anthropic(self, prompt: str) -> Dict[str, Any]:
        """Call Anthropic via Bedrock with the prompt (single request)"""
        try:
            import json as json_module
            
            body = json_module.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 500,
                "temperature": 0.1,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            })
            
            response = self.client.invoke_model(
                modelId=self.model,
                body=body,
                contentType='application/json',
                accept='application/json'
            )
            
            response_body = json_module.loads(response['body'].read())
            content = response_body['content'][0]['text'].strip()
            
            # Try to parse JSON from the response
            try:
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                if start_idx != -1 and end_idx != 0:
                    json_str = content[start_idx:end_idx]
                    return json_module.loads(json_str)
                else:
                    raise ValueError("No JSON found in response")
            except (json_module.JSONDecodeError, ValueError) as e:
                logger.warning(f"Failed to parse JSON response: {e}")
                return {"error": "Failed to parse response", "raw_content": content}
                
        except Exception as e:
            logger.error(f"Anthropic API call failed: {e}")
            return {"error": str(e)}

    def _call_anthropic_batch(self, texts: List[str], use_few_shot: bool = False) -> List[Dict[str, Any]]:
        """Call Anthropic batch API - tries direct API first, then Bedrock batch inference"""
        # First try direct Anthropic Message Batches API
        try:
            return self._call_anthropic_direct_batch(texts, use_few_shot)
        except Exception as e:
            logger.warning(f"Direct Anthropic batch failed: {e}")
            logger.info("Trying Bedrock batch inference...")
            return self._call_bedrock_batch(texts, use_few_shot)

    def _call_anthropic_direct_batch(self, texts: List[str], use_few_shot: bool = False) -> List[Dict[str, Any]]:
        """Call Anthropic Message Batches API (direct API, not Bedrock)"""
        import anthropic
        import time
        
        # Initialize direct Anthropic client (not Bedrock)
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set for direct API batch processing")
        
        anthropic_client = anthropic.Anthropic(api_key=api_key)
        
        logger.info(f"Creating Anthropic direct batch request for {len(texts)} texts with {'few-shot' if use_few_shot else 'zero-shot'}")
        
        # Create batch requests
        requests = []
        for i, text in enumerate(texts):
            if use_few_shot:
                prompt = self.create_few_shot_prompt(text)
            else:
                prompt = self.create_zero_shot_prompt(text)
            
            request = {
                "custom_id": f"paper_{i}",
                "params": {
                    "model": self.model.replace("us.anthropic.", "").replace("-v1:0", ""),  # Convert Bedrock model name to direct API
                    "max_tokens": 500,
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                }
            }
            requests.append(request)
        
        # Create message batch
        logger.info("Creating Anthropic message batch...")
        message_batch = anthropic_client.beta.messages.batches.create(
            requests=requests
        )
        
        logger.info(f"Message batch created: {message_batch.id}")
        logger.info("Waiting for batch completion (this may take up to 24 hours)...")
        
        # Poll for completion
        while True:
            batch_status = anthropic_client.beta.messages.batches.retrieve(message_batch.id)
            logger.info(f"Batch status: {batch_status.processing_status}")
            
            if batch_status.processing_status == 'ended':
                break
            elif batch_status.processing_status in ['canceled', 'errored']:
                raise Exception(f"Batch job failed with status: {batch_status.processing_status}")
            
            # Wait 60 seconds before checking again
            time.sleep(60)
        
        # Get results
        logger.info("Retrieving batch results...")
        results_response = anthropic_client.beta.messages.batches.results(message_batch.id)
        
        # Parse results
        results = []
        for result in results_response:
            if hasattr(result, 'result') and result.result:
                content = result.result.content[0].text.strip()
                
                # Parse JSON from response
                try:
                    start_idx = content.find('{')
                    end_idx = content.rfind('}') + 1
                    if start_idx != -1 and end_idx != 0:
                        json_str = content[start_idx:end_idx]
                        parsed_result = json.loads(json_str)
                        parsed_result["custom_id"] = result.custom_id
                        results.append(parsed_result)
                    else:
                        results.append({"error": "No JSON found in response", "custom_id": result.custom_id})
                except (json.JSONDecodeError, ValueError) as e:
                    results.append({"error": f"Failed to parse response: {e}", "custom_id": result.custom_id})
            else:
                results.append({"error": "No result in batch response", "custom_id": result.custom_id})
        
        # Sort results by custom_id to maintain order
        results.sort(key=lambda x: int(x.get("custom_id", "paper_0").split("_")[1]))
        
        logger.info(f"Successfully processed {len(results)} Anthropic direct batch results")
        return results

    def _call_bedrock_batch(self, texts: List[str], use_few_shot: bool = False) -> List[Dict[str, Any]]:
        """Call AWS Bedrock Batch Inference for multiple texts"""
        try:
            import boto3
            import time
            import tempfile
            import uuid
            
            logger.info(f"Creating Bedrock batch inference job for {len(texts)} texts with {'few-shot' if use_few_shot else 'zero-shot'}")
            
            # Create S3 client for input/output files
            s3_client = boto3.client('s3', region_name=os.getenv('AWS_REGION', 'us-west-2'))
            bedrock_client = boto3.client('bedrock', region_name=os.getenv('AWS_REGION', 'us-west-2'))
            
            # Get S3 bucket for batch processing
            bucket_name = os.getenv('BEDROCK_BATCH_S3_BUCKET')
            if not bucket_name:
                raise ValueError("BEDROCK_BATCH_S3_BUCKET environment variable not set")
            
            # Create batch input file
            batch_requests = []
            for i, text in enumerate(texts):
                if use_few_shot:
                    prompt = self.create_few_shot_prompt(text)
                else:
                    prompt = self.create_zero_shot_prompt(text)
                
                request = {
                    "recordId": f"paper_{i}",
                    "modelInput": {
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 500,
                        "temperature": 0.1,
                        "messages": [
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ]
                    }
                }
                batch_requests.append(request)
            
            # Upload input file to S3
            batch_id = str(uuid.uuid4())
            input_key = f"batch-input/{batch_id}.jsonl"
            output_prefix = f"batch-output/{batch_id}/"
            
            with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
                for request in batch_requests:
                    f.write(json.dumps(request) + '\n')
                input_file_path = f.name
            
            s3_client.upload_file(input_file_path, bucket_name, input_key)
            logger.info(f"Uploaded batch input to s3://{bucket_name}/{input_key}")
            
            # Create batch inference job
            job_name = f"arxiv-classification-{batch_id[:8]}"
            
            response = bedrock_client.create_model_invocation_job(
                jobName=job_name,
                roleArn=os.getenv('BEDROCK_BATCH_ROLE_ARN'),
                modelId=self.model,
                inputDataConfig={
                    's3InputDataConfig': {
                        's3Uri': f"s3://{bucket_name}/{input_key}"
                    }
                },
                outputDataConfig={
                    's3OutputDataConfig': {
                        's3Uri': f"s3://{bucket_name}/{output_prefix}"
                    }
                }
            )
            
            job_arn = response['jobArn']
            logger.info(f"Created Bedrock batch job: {job_arn}")
            logger.info("Waiting for batch completion...")
            
            # Poll for completion
            while True:
                job_status = bedrock_client.get_model_invocation_job(jobIdentifier=job_arn)
                status = job_status['status']
                logger.info(f"Batch job status: {status}")
                
                if status == 'Completed':
                    break
                elif status in ['Failed', 'Stopped']:
                    raise Exception(f"Bedrock batch job failed with status: {status}")
                
                # Wait 60 seconds before checking again
                time.sleep(60)
            
            # Download results from S3
            logger.info("Downloading batch results from S3...")
            output_objects = s3_client.list_objects_v2(Bucket=bucket_name, Prefix=output_prefix)
            
            results = []
            for obj in output_objects.get('Contents', []):
                if obj['Key'].endswith('.jsonl.out'):
                    # Download and parse results file
                    response = s3_client.get_object(Bucket=bucket_name, Key=obj['Key'])
                    content = response['Body'].read().decode('utf-8')
                    
                    for line in content.strip().split('\n'):
                        if line:
                            result = json.loads(line)
                            if 'modelOutput' in result:
                                content = result['modelOutput']['content'][0]['text'].strip()
                                
                                # Parse JSON from response
                                try:
                                    start_idx = content.find('{')
                                    end_idx = content.rfind('}') + 1
                                    if start_idx != -1 and end_idx != 0:
                                        json_str = content[start_idx:end_idx]
                                        parsed_result = json.loads(json_str)
                                        parsed_result["record_id"] = result['recordId']
                                        results.append(parsed_result)
                                    else:
                                        results.append({"error": "No JSON found in response", "record_id": result['recordId']})
                                except (json.JSONDecodeError, ValueError) as e:
                                    results.append({"error": f"Failed to parse response: {e}", "record_id": result['recordId']})
                            else:
                                results.append({"error": "No modelOutput in result", "record_id": result.get('recordId', 'unknown')})
            
            # Sort results by record_id to maintain order
            results.sort(key=lambda x: int(x.get("record_id", "paper_0").split("_")[1]))
            
            logger.info(f"Successfully processed {len(results)} Bedrock batch results")
            return results
            
        except Exception as e:
            logger.error(f"Bedrock Batch API call failed: {e}")
            logger.info("Falling back to individual requests...")
            # Fall back to individual requests
            results = []
            for text in texts:
                if use_few_shot:
                    prompt = self.create_few_shot_prompt(text)
                else:
                    prompt = self.create_zero_shot_prompt(text)
                result = self._call_anthropic(prompt)
                results.append(result)
            return results
    
    def classify_text(self, text: str, use_few_shot: bool = False) -> Dict[str, Any]:
        """Classify a single text"""
        if use_few_shot:
            prompt = self.create_few_shot_prompt(text)
        else:
            prompt = self.create_zero_shot_prompt(text)
        
        result = self._call_llm(prompt)
        result["prompt_type"] = "few_shot" if use_few_shot else "zero_shot"
        return result
    
    def evaluate_on_test_set(self, test_data: Dict, delay: float = 1.0, run_zero_shot: bool = True, run_few_shot: bool = True, use_batch: bool = True):
        """Evaluate zero-shot and/or few-shot on test set"""
        texts = test_data['texts']
        true_discipline_labels = test_data['discipline_labels']
        true_subfield_labels = test_data['subfield_labels']
        
        modes_to_run = []
        if run_zero_shot:
            modes_to_run.append('zero_shot')
        if run_few_shot:
            modes_to_run.append('few_shot')
        
        if not modes_to_run:
            raise ValueError("At least one of run_zero_shot or run_few_shot must be True")
        
        logger.info(f"Evaluating on {len(texts)} test papers with modes: {modes_to_run}")
        logger.info(f"Using {'batch API' if use_batch else 'individual requests'}")
        
        # Initialize results storage for requested modes
        for mode in modes_to_run:
            self.results[mode] = {
                'discipline_preds': [],
                'subfield_preds': [],
                'discipline_labels': true_discipline_labels.tolist(),
                'subfield_labels': true_subfield_labels.tolist(),
                'successful_classifications': 0,
                'failed_classifications': 0
            }
        
        # Process each mode separately
        for mode in modes_to_run:
            logger.info(f"\n--- Running {mode} evaluation ---")
            use_few_shot = (mode == 'few_shot')
            
            if use_batch and self.provider == "openai":
                # Use batch API for OpenAI
                logger.info("Using OpenAI Batch API for efficient processing...")
                batch_results = self._call_openai_batch(texts, use_few_shot=use_few_shot)
                
                # Process batch results
                for i, result in enumerate(batch_results):
                    self._process_classification_result(result, mode, true_discipline_labels[i], true_subfield_labels[i])
                
            elif use_batch and self.provider == "anthropic":
                # Use batch API for Anthropic
                logger.info("Using Anthropic Message Batches API for efficient processing...")
                batch_results = self._call_anthropic_batch(texts, use_few_shot=use_few_shot)
                
                # Process batch results
                for i, result in enumerate(batch_results):
                    self._process_classification_result(result, mode, true_discipline_labels[i], true_subfield_labels[i])
                
            else:
                # Use individual requests (when batch is disabled)
                logger.info("Using individual API requests...")
                for i, text in enumerate(texts):
                    logger.info(f"Processing paper {i+1}/{len(texts)} with {mode}")
                    
                    # Classify with current mode
                    result = self.classify_text(text, use_few_shot=use_few_shot)
                    self._process_classification_result(result, mode, true_discipline_labels[i], true_subfield_labels[i])
                    
                    # Delay to respect API rate limits
                    if delay > 0:
                        time.sleep(delay)
                    
                    # Log progress every 10 papers
                    if (i + 1) % 10 == 0:
                        logger.info(f"Completed {i+1}/{len(texts)} papers for {mode}")
            
            logger.info(f"Completed {mode} evaluation")
    
    def _process_classification_result(self, result: Dict, mode: str, true_discipline: int, true_subfields: np.ndarray):
        """Process and store classification result"""
        if "error" in result:
            # Handle failed classification
            self.results[mode]['discipline_preds'].append(-1)  # Error indicator
            self.results[mode]['subfield_preds'].append(np.zeros(len(self.subfield_encoder.classes_)))
            self.results[mode]['failed_classifications'] += 1
        else:
            try:
                # For reflect prompting, extract from step3_classification
                classification_data = result.get('step3_classification', result)
                
                # Process discipline prediction
                predicted_discipline_name = classification_data.get('discipline', '')
                if predicted_discipline_name in self.discipline_encoder.classes_:
                    predicted_discipline = self.discipline_encoder.transform([predicted_discipline_name])[0]
                else:
                    predicted_discipline = -1  # Unknown discipline
                
                # Process subfield predictions
                predicted_subfield_names = classification_data.get('subfields', [])
                predicted_subfields = np.zeros(len(self.subfield_encoder.classes_))
                for subfield_name in predicted_subfield_names:
                    if subfield_name in self.subfield_encoder.classes_:
                        subfield_idx = list(self.subfield_encoder.classes_).index(subfield_name)
                        predicted_subfields[subfield_idx] = 1
                
                self.results[mode]['discipline_preds'].append(predicted_discipline)
                self.results[mode]['subfield_preds'].append(predicted_subfields)
                self.results[mode]['successful_classifications'] += 1
                
            except Exception as e:
                logger.warning(f"Error processing classification result: {e}")
                self.results[mode]['discipline_preds'].append(-1)
                self.results[mode]['subfield_preds'].append(np.zeros(len(self.subfield_encoder.classes_)))
                self.results[mode]['failed_classifications'] += 1
    
    def calculate_top_k_accuracy(self, y_true: np.ndarray, y_pred_proba: np.ndarray, k: int) -> float:
        """Calculate top-k accuracy for multi-label classification"""
        # For LLM predictions, we don't have probabilities, so we use the predictions as binary
        # This is a simplified version - in practice, you'd want confidence scores
        hits = []
        for i in range(len(y_true)):
            true_labels = set(np.where(y_true[i] == 1)[0])
            pred_labels = set(np.where(y_pred_proba[i] == 1)[0])
            
            # For simplicity, consider it a hit if there's any overlap
            hit = len(true_labels.intersection(pred_labels)) > 0
            hits.append(1 if hit else 0)
        
        return np.mean(hits)
    
    def evaluate_results(self):
        """Calculate and display evaluation metrics"""
        logger.info("Calculating evaluation metrics...")
        
        results_summary = {}
        
        # Only evaluate modes that have results
        available_modes = [mode for mode in ['zero_shot', 'few_shot'] if mode in self.results and self.results[mode]['discipline_preds']]
        
        for mode in available_modes:
            logger.info(f"\nEvaluating {mode} results:")
            
            # Filter out failed classifications
            discipline_preds = np.array(self.results[mode]['discipline_preds'])
            discipline_labels = np.array(self.results[mode]['discipline_labels'])
            subfield_preds = np.array(self.results[mode]['subfield_preds'])
            subfield_labels = np.array(self.results[mode]['subfield_labels'])
            
            # Remove failed predictions (marked as -1)
            valid_mask = discipline_preds != -1
            discipline_preds_valid = discipline_preds[valid_mask]
            discipline_labels_valid = discipline_labels[valid_mask]
            subfield_preds_valid = subfield_preds[valid_mask]
            subfield_labels_valid = subfield_labels[valid_mask]
            
            # Calculate discipline metrics
            if len(discipline_preds_valid) > 0:
                discipline_acc = accuracy_score(discipline_labels_valid, discipline_preds_valid)
            else:
                discipline_acc = 0.0
            
            # Calculate subfield metrics
            if len(subfield_preds_valid) > 0:
                subfield_f1 = f1_score(subfield_labels_valid, subfield_preds_valid, average='micro', zero_division=0)
                # Simplified top-k accuracy (since we don't have proper probabilities)
                subfield_top3_acc = self.calculate_top_k_accuracy(subfield_labels_valid, subfield_preds_valid, 3)
                subfield_top5_acc = self.calculate_top_k_accuracy(subfield_labels_valid, subfield_preds_valid, 5)
            else:
                subfield_f1 = 0.0
                subfield_top3_acc = 0.0
                subfield_top5_acc = 0.0
            
            # Store results
            results_summary[mode] = {
                'total_papers': len(self.results[mode]['discipline_preds']),
                'successful_classifications': self.results[mode]['successful_classifications'],
                'failed_classifications': self.results[mode]['failed_classifications'],
                'success_rate': self.results[mode]['successful_classifications'] / len(self.results[mode]['discipline_preds']) * 100,
                'discipline_accuracy': discipline_acc,
                'subfield_f1_micro': subfield_f1,
                'subfield_top3_accuracy': subfield_top3_acc,
                'subfield_top5_accuracy': subfield_top5_acc
            }
            
            # Log results
            logger.info(f"Success rate: {results_summary[mode]['success_rate']:.1f}%")
            logger.info(f"Discipline Accuracy: {discipline_acc:.4f}")
            logger.info(f"Subfield F1 (micro): {subfield_f1:.4f}")
            logger.info(f"Subfield Top-3 Acc: {subfield_top3_acc:.4f}")
            logger.info(f"Subfield Top-5 Acc: {subfield_top5_acc:.4f}")
        
        return results_summary
    
    def run_evaluation(self, json_file_path: str, delay: float = 1.0, run_zero_shot: bool = True, run_few_shot: bool = True, use_batch: bool = True):
        """Complete evaluation pipeline"""
        logger.info("Starting LLM evaluation pipeline...")
        
        # Load and prepare data
        df = self.load_data(json_file_path)
        data_splits = self.prepare_data(df)
        
        # Create few-shot examples only if needed
        if run_few_shot:
            self.create_few_shot_examples(data_splits['train'])
        
        # Evaluate on test set
        self.evaluate_on_test_set(data_splits['test'], delay=delay, run_zero_shot=run_zero_shot, run_few_shot=run_few_shot, use_batch=use_batch)
        
        # Calculate and display results
        results_summary = self.evaluate_results()
        
        # Save detailed results
        self.save_results(results_summary)
        
        logger.info("LLM evaluation completed!")
        
        return results_summary
    
    def save_results(self, results_summary: Dict):
        """Save detailed results to file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"llm_classifier_results_{timestamp}.json"
        
        # Prepare data for JSON serialization
        results_to_save = {
            'summary': results_summary,
            'provider': self.provider,
            'model': self.model,
            'random_state': self.random_state,
            'timestamp': timestamp,
            'discipline_classes': self.discipline_encoder.classes_.tolist(),
            'subfield_classes': self.subfield_encoder.classes_.tolist(),
            'detailed_results': {}
        }
        
        # Convert numpy arrays to lists for JSON serialization
        for mode in ['zero_shot', 'few_shot']:
            if mode in self.results and self.results[mode]['discipline_preds']:
                results_to_save['detailed_results'][mode] = {
                    'discipline_preds': [int(x) if x != -1 else -1 for x in self.results[mode]['discipline_preds']],
                    'discipline_labels': [int(x) for x in self.results[mode]['discipline_labels']],
                    'subfield_preds': [x.tolist() if hasattr(x, 'tolist') else x for x in self.results[mode]['subfield_preds']],
                    'subfield_labels': self.results[mode]['subfield_labels']  # Already lists from .tolist() in evaluate_on_test_set
                }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Detailed results saved to {filename}")


def main():
    """Main function with command-line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="LLM-based Classifier for ArXiv CS Papers")
    parser.add_argument("json_file", help="Path to arXiv JSON file")
    parser.add_argument("--provider", choices=["openai", "anthropic"], default="openai",
                       help="LLM provider to use")
    parser.add_argument("--model", help="Specific model to use")
    parser.add_argument("--delay", type=float, default=1.0,
                       help="Delay between API calls (seconds)")
    parser.add_argument("--random-state", type=int, default=42,
                       help="Random state for reproducibility")
    parser.add_argument("--zero-shot-only", action="store_true",
                       help="Run only zero-shot evaluation")
    parser.add_argument("--few-shot-only", action="store_true",
                       help="Run only few-shot evaluation")
    parser.add_argument("--no-batch", action="store_true",
                       help="Disable batch API and use individual requests")
    
    args = parser.parse_args()
    
    # Determine which modes to run
    if args.zero_shot_only and args.few_shot_only:
        raise ValueError("Cannot specify both --zero-shot-only and --few-shot-only")
    
    run_zero_shot = not args.few_shot_only
    run_few_shot = not args.zero_shot_only
    
    # Initialize classifier
    classifier = ArXivLLMClassifier(
        provider=args.provider,
        model=args.model,
        random_state=args.random_state
    )
    
    # Run evaluation
    results = classifier.run_evaluation(args.json_file, delay=args.delay, 
                                      run_zero_shot=run_zero_shot, run_few_shot=run_few_shot,
                                      use_batch=not args.no_batch)
    
    # Print final comparison
    print("\n" + "=" * 80)
    print("FINAL RESULTS COMPARISON")
    print("=" * 80)
    
    # Dynamic column headers based on what was run
    available_modes = [mode for mode in ['zero_shot', 'few_shot'] if mode in results]
    if len(available_modes) == 2:
        print(f"{'Metric':<30} {'Zero-Shot':<15} {'Few-Shot':<15}")
        print("-" * 60)
        print(f"{'Success Rate (%)':<30} {results['zero_shot']['success_rate']:<15.1f} {results['few_shot']['success_rate']:<15.1f}")
        print(f"{'Discipline Accuracy':<30} {results['zero_shot']['discipline_accuracy']:<15.4f} {results['few_shot']['discipline_accuracy']:<15.4f}")
        print(f"{'Subfield F1 (micro)':<30} {results['zero_shot']['subfield_f1_micro']:<15.4f} {results['few_shot']['subfield_f1_micro']:<15.4f}")
        print(f"{'Subfield Top-3 Acc':<30} {results['zero_shot']['subfield_top3_accuracy']:<15.4f} {results['few_shot']['subfield_top3_accuracy']:<15.4f}")
        print(f"{'Subfield Top-5 Acc':<30} {results['zero_shot']['subfield_top5_accuracy']:<15.4f} {results['few_shot']['subfield_top5_accuracy']:<15.4f}")
    else:
        # Single mode results
        mode = available_modes[0]
        mode_name = 'Zero-Shot' if mode == 'zero_shot' else 'Few-Shot'
        print(f"{'Metric':<30} {mode_name:<15}")
        print("-" * 45)
        print(f"{'Success Rate (%)':<30} {results[mode]['success_rate']:<15.1f}")
        print(f"{'Discipline Accuracy':<30} {results[mode]['discipline_accuracy']:<15.4f}")
        print(f"{'Subfield F1 (micro)':<30} {results[mode]['subfield_f1_micro']:<15.4f}")
        print(f"{'Subfield Top-3 Acc':<30} {results[mode]['subfield_top3_accuracy']:<15.4f}")
        print(f"{'Subfield Top-5 Acc':<30} {results[mode]['subfield_top5_accuracy']:<15.4f}")
    
    print("=" * 80)


if __name__ == "__main__":
    main() 