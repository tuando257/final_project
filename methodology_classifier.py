#!/usr/bin/env python3

"""
Methodology Classifier for ArXiv CS Abstracts
Uses Reflect Prompting with OpenAI or Anthropic (Bedrock) to classify research methodologies
"""

import json
import os
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MethodologyClassifier:
    def __init__(self, provider: str = "openai", model: str = None):
        """
        Initialize the methodology classifier
        
        Args:
            provider: "openai" or "anthropic"
            model: Specific model to use (optional)
        """
        self.provider = provider.lower()
        self.client = None
        self.model = model
        
        # Methodology definitions from the user requirements
        self.methodology_labels = [
            "theoretical_analysis_and_design",
            "experimental_evaluation_and_benchmarking", 
            "systems_prototyping_and_measurement",
            "human_centered_studies",
            "data_collection_and_simulation",
            "literature_review_and_synthesis"
        ]
        
        self.methodology_to_readable = {
            "theoretical_analysis_and_design": "Theoretical Analysis & Algorithm Design",
            "experimental_evaluation_and_benchmarking": "Experimental Evaluation & Benchmarking",
            "systems_prototyping_and_measurement": "Systems Prototyping & Measurement",
            "human_centered_studies": "Human-Centered Studies",
            "data_collection_and_simulation": "Data Collection & Simulation",
            "literature_review_and_synthesis": "Literature Review & Synthesis"
        }
        
        self.methodology_descriptions = {
            "theoretical_analysis_and_design": "Algorithm design, complexity analysis, formal proofs, mathematical modeling, theoretical foundations",
            "experimental_evaluation_and_benchmarking": "Controlled experiments, ML model evaluation, performance benchmarking, ablation studies, statistical hypothesis testing",
            "systems_prototyping_and_measurement": "System implementation, prototyping, deployment evaluation, network measurement, security analysis",
            "human_centered_studies": "User studies, surveys, interviews, field studies, human-computer interaction research",
            "data_collection_and_simulation": "Dataset creation, data preprocessing, computational simulation, synthetic data generation",
            "literature_review_and_synthesis": "Systematic literature reviews, meta-analysis, survey papers, replication studies"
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
    
    def _create_reflect_prompt(self, abstract: str, title: str) -> str:
        """Create a reflect prompting structure for methodology classification"""
        
        methodology_info = "\\n".join([
            f"- {label}: {self.methodology_to_readable[label]}\\n  Description: {self.methodology_descriptions[label]}"
            for label in self.methodology_labels
        ])
        
        prompt = f"""You are an expert computer science researcher tasked with classifying research methodologies used in academic papers based on their abstracts.

METHODOLOGY CATEGORIES:
{methodology_info}

PAPER TO ANALYZE:
Title: {title}
Abstract: {abstract}

TASK: Use Reflect Prompting to classify this paper's methodology. Follow these steps:

STEP 1 - INITIAL ANALYSIS:
Carefully read the abstract and identify:
- What research methods are described?
- What type of work is being conducted?
- What validation approaches are mentioned?
- What kind of contributions are claimed?

STEP 2 - REFLECTION:
Now reflect on your initial analysis:
- Which methodology category best matches the primary research approach?
- Are there any secondary methodologies that are also important?
- What specific keywords or phrases support your classification?
- Could this abstract fit multiple categories? If so, which is the PRIMARY one?

STEP 3 - FINAL CLASSIFICATION:
Based on your analysis and reflection, provide:
1. Primary methodology (choose exactly ONE from the list above)
2. Confidence level (0-100, where 100 is very confident)
3. Brief justification (1-2 sentences)

FORMAT YOUR RESPONSE AS JSON:
{{
  "step1_analysis": "Your initial analysis here",
  "step2_reflection": "Your reflection here", 
  "step3_classification": {{
    "primary_methodology": "methodology_label_here",
    "confidence": 85,
    "justification": "Brief explanation here"
  }}
}}

Ensure you select exactly one methodology from: {', '.join(self.methodology_labels)}"""
        
        return prompt
    
    def _call_openai(self, prompt: str) -> Dict[str, Any]:
        """Call OpenAI API with the prompt"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert computer science researcher specializing in methodology classification."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # Lower temperature for more consistent classification
                max_tokens=1500
            )
            
            content = response.choices[0].message.content.strip()
            
            # Try to parse JSON from the response
            try:
                # Find JSON in the response (it might have extra text)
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
    
    def _call_anthropic(self, prompt: str) -> Dict[str, Any]:
        """Call Anthropic via Bedrock with the prompt"""
        try:
            import json as json_module
            
            body = json_module.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1500,
                "temperature": 0.3,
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
    
    def classify_methodology(self, abstract: str, title: str) -> Dict[str, Any]:
        """
        Classify the methodology for a single abstract using Reflect Prompting
        
        Args:
            abstract: The paper abstract
            title: The paper title
            
        Returns:
            Dictionary with classification results
        """
        prompt = self._create_reflect_prompt(abstract, title)
        
        if self.provider == "openai":
            result = self._call_openai(prompt)
        elif self.provider == "anthropic":
            result = self._call_anthropic(prompt)
        else:
            return {"error": f"Unsupported provider: {self.provider}"}
        
        # Add metadata
        result["provider"] = self.provider
        result["model"] = self.model
        result["timestamp"] = datetime.now().isoformat()
        
        return result
    
    def process_arxiv_json(self, json_file_path: str, output_file: str = None, 
                          batch_size: int = 10, delay: float = 1.0) -> str:
        """
        Process all abstracts from arXiv JSON file and classify methodologies
        
        Args:
            json_file_path: Path to the arXiv results JSON file
            output_file: Output file path (auto-generated if None)
            batch_size: Number of papers to process before saving intermediate results
            delay: Delay between API calls (seconds)
            
        Returns:
            Output file path
        """
        logger.info(f"Loading abstracts from {json_file_path}")
        
        # Load the arXiv data
        with open(json_file_path, 'r', encoding='utf-8') as f:
            arxiv_data = json.load(f)
        
        # Create output filename if not provided
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = f"arxiv_with_methodologies_{timestamp}.json"
        
        # Count total papers
        total_papers = sum(len(subfield_data['papers']) for subfield_data in arxiv_data.values())
        logger.info(f"Found {total_papers} papers across {len(arxiv_data)} subfields")
        
        processed_count = 0
        success_count = 0
        error_count = 0
        
        # Process each subfield
        for subfield_code, subfield_data in arxiv_data.items():
            logger.info(f"Processing {subfield_code}: {subfield_data['name']} ({len(subfield_data['papers'])} papers)")
            
            # Process each paper in the subfield
            for i, paper in enumerate(subfield_data['papers']):
                processed_count += 1
                
                try:
                    # Extract paper info
                    title = paper.get('title', 'No title')
                    abstract = paper.get('summary', '')
                    
                    if not abstract:
                        logger.warning(f"No abstract found for paper {processed_count}")
                        paper['methodology_classification'] = {"error": "No abstract available"}
                        error_count += 1
                        continue
                    
                    logger.info(f"Classifying paper {processed_count}/{total_papers}: {title[:60]}...")
                    
                    # Classify methodology
                    classification_result = self.classify_methodology(abstract, title)
                    
                    # Add classification to paper
                    paper['methodology_classification'] = classification_result
                    
                    if 'error' in classification_result:
                        error_count += 1
                        logger.warning(f"Classification failed for paper {processed_count}")
                    else:
                        success_count += 1
                        
                        # Log the classification if successful
                        if 'step3_classification' in classification_result:
                            method = classification_result['step3_classification'].get('primary_methodology', 'unknown')
                            confidence = classification_result['step3_classification'].get('confidence', 0)
                            logger.info(f"  → Classified as: {method} (confidence: {confidence})")
                    
                    # Save intermediate results every batch_size papers
                    if processed_count % batch_size == 0:
                        logger.info(f"Saving intermediate results after {processed_count} papers...")
                        with open(output_file, 'w', encoding='utf-8') as f:
                            json.dump(arxiv_data, f, indent=2, ensure_ascii=False)
                    
                    # Delay to be respectful to API rate limits
                    if delay > 0:
                        time.sleep(delay)
                        
                except Exception as e:
                    logger.error(f"Unexpected error processing paper {processed_count}: {e}")
                    paper['methodology_classification'] = {"error": f"Processing failed: {str(e)}"}
                    error_count += 1
        
        # Save final results
        logger.info("Saving final results...")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(arxiv_data, f, indent=2, ensure_ascii=False)
        
        # Print summary
        logger.info("=" * 60)
        logger.info("METHODOLOGY CLASSIFICATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total papers processed: {processed_count}")
        logger.info(f"Successful classifications: {success_count}")
        logger.info(f"Failed classifications: {error_count}")
        logger.info(f"Success rate: {success_count/processed_count*100:.1f}%")
        logger.info(f"Results saved to: {output_file}")
        
        return output_file
    
    def analyze_methodology_distribution(self, classified_json_file: str):
        """Analyze and display methodology distribution from classified results"""
        logger.info(f"Analyzing methodology distribution from {classified_json_file}")
        
        with open(classified_json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        methodology_counts = {method: 0 for method in self.methodology_labels}
        total_classified = 0
        total_errors = 0
        
        # Count methodologies
        for subfield_data in data.values():
            for paper in subfield_data['papers']:
                classification = paper.get('methodology_classification', {})
                
                if 'error' in classification:
                    total_errors += 1
                elif 'step3_classification' in classification:
                    method = classification['step3_classification'].get('primary_methodology')
                    if method in methodology_counts:
                        methodology_counts[method] += 1
                        total_classified += 1
        
        # Display results
        print("\\n" + "=" * 80)
        print("METHODOLOGY DISTRIBUTION ANALYSIS")
        print("=" * 80)
        
        for method, count in sorted(methodology_counts.items(), key=lambda x: x[1], reverse=True):
            readable_name = self.methodology_to_readable[method]
            percentage = (count / total_classified * 100) if total_classified > 0 else 0
            print(f"{readable_name:45} | {count:4} papers ({percentage:5.1f}%)")
        
        print("-" * 80)
        print(f"Total classified: {total_classified}")
        print(f"Total errors: {total_errors}")
        print(f"Classification rate: {total_classified/(total_classified+total_errors)*100:.1f}%")
        print("=" * 80)


def main():
    """Main function with command-line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Classify methodologies in arXiv CS abstracts")
    parser.add_argument("input_file", help="Path to arXiv JSON file")
    parser.add_argument("--provider", choices=["openai", "anthropic"], default="openai",
                       help="AI provider to use")
    parser.add_argument("--model", help="Specific model to use")
    parser.add_argument("--output", help="Output file path")
    parser.add_argument("--batch-size", type=int, default=10,
                       help="Batch size for intermediate saves")
    parser.add_argument("--delay", type=float, default=1.0,
                       help="Delay between API calls (seconds)")
    parser.add_argument("--analyze-only", help="Only analyze existing classified file")
    
    args = parser.parse_args()
    
    if args.analyze_only:
        classifier = MethodologyClassifier(provider=args.provider, model=args.model)
        classifier.analyze_methodology_distribution(args.analyze_only)
        return
    
    # Initialize classifier
    classifier = MethodologyClassifier(provider=args.provider, model=args.model)
    
    # Process the arXiv file
    output_file = classifier.process_arxiv_json(
        args.input_file,
        args.output,
        args.batch_size,
        args.delay
    )
    
    # Analyze results
    classifier.analyze_methodology_distribution(output_file)


# Example usage functions for interactive use

def classify_single_paper(title: str, abstract: str, provider: str = "openai"):
    """Classify methodology for a single paper"""
    classifier = MethodologyClassifier(provider=provider)
    result = classifier.classify_methodology(abstract, title)
    
    if 'step3_classification' in result:
        method = result['step3_classification']['primary_methodology']
        confidence = result['step3_classification']['confidence']
        justification = result['step3_classification']['justification']
        
        print(f"Paper: {title[:60]}...")
        print(f"Primary Methodology: {classifier.methodology_to_readable[method]}")
        print(f"Confidence: {confidence}%")
        print(f"Justification: {justification}")
    else:
        print(f"Classification failed: {result.get('error', 'Unknown error')}")
    
    return result

def test_reflect_prompting():
    """Test the reflect prompting with a sample abstract"""
    sample_title = "Deep Reinforcement Learning for Autonomous Navigation"
    sample_abstract = """This paper presents a novel deep reinforcement learning approach 
    for autonomous navigation in complex environments. We design a new neural network 
    architecture and train it using proximal policy optimization. Extensive experiments 
    on simulated environments demonstrate superior performance compared to baseline methods. 
    We evaluate our approach across multiple metrics including success rate, path efficiency, 
    and computational requirements."""
    
    print("Testing Reflect Prompting with sample paper:")
    classify_single_paper(sample_title, sample_abstract)


if __name__ == "__main__":
    main() 