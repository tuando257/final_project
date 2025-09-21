#!/usr/bin/env python3

"""
Recovery script for retrying failed arXiv fetches
Useful when some subfields fail due to connection issues
"""

from arxiv_cs_fetcher import ArxivCSFetcher
import json
import os
from datetime import datetime

def retry_failed_subfields(existing_results_file=None, max_results_per_field=300):
    """
    Retry fetching from subfields that returned 0 papers
    
    Args:
        existing_results_file: JSON file with previous results (optional)
        max_results_per_field: Number of papers to fetch per subfield
    """
    fetcher = ArxivCSFetcher()
    
    # Load existing results if provided
    if existing_results_file and os.path.exists(existing_results_file):
        print(f"Loading existing results from {existing_results_file}")
        with open(existing_results_file, 'r', encoding='utf-8') as f:
            fetcher.results = json.load(f)
        
        # Find failed subfields (0 papers)
        failed_subfields = [
            code for code, data in fetcher.results.items() 
            if data.get('count', 0) == 0
        ]
        
        if not failed_subfields:
            print("✅ No failed subfields found! All subfields have papers.")
            return
        
        print(f"Found {len(failed_subfields)} failed subfields to retry:")
        for code in failed_subfields:
            print(f"  - {code}: {fetcher.results[code]['name']}")
        
    else:
        print("No existing results file provided. Will try all subfields.")
        failed_subfields = list(fetcher.cs_subfields.keys())
    
    print(f"\nRetrying {len(failed_subfields)} subfields...")
    print("Using conservative approach with longer delays...")
    
    successful_retries = 0
    still_failed = 0
    
    for i, code in enumerate(failed_subfields, 1):
        name = fetcher.cs_subfields.get(code, 'Unknown')
        print(f"\nRetrying {code} ({name}) - {i}/{len(failed_subfields)}")
        
        # Use more aggressive retry settings
        papers = fetcher.fetch_abstracts(code, max_results_per_field, max_retries=5)
        
        if papers:
            successful_retries += 1
            print(f"  ✅ Success! Retrieved {len(papers)} papers")
        else:
            still_failed += 1
            print(f"  ❌ Still failed (0 papers)")
        
        # Update results
        fetcher.results[code] = {
            'name': name,
            'count': len(papers),
            'papers': papers
        }
        
        # Longer delays for retry attempts
        if i < len(failed_subfields):
            delay = 1 if papers else 12  # Even longer delays
            print(f"  → Waiting {delay} seconds before next retry...")
            import time
            time.sleep(delay)
    
    print(f"\n📊 Retry Summary:")
    print(f"  Successful retries: {successful_retries}")
    print(f"  Still failed: {still_failed}")
    
    # Save updated results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_filename = f"arxiv_cs_abstracts_retry_{timestamp}.json"
    csv_filename = f"arxiv_cs_abstracts_retry_{timestamp}.csv"
    
    fetcher.save_to_json(json_filename)
    fetcher.save_to_csv(csv_filename)
    
    # Print summary
    fetcher.print_summary()
    
    return fetcher

def quick_test_connection():
    """Quick test to check if arXiv API is accessible"""
    print("Quick Connection Test to arXiv API")
    print("=" * 40)
    
    fetcher = ArxivCSFetcher()
    
    # Test with a few different subfields
    test_fields = ['cs.LG', 'cs.AI', 'cs.CV', 'cs.DB']
    
    for field in test_fields:
        print(f"\nTesting {field}...")
        papers = fetcher.fetch_abstracts(field, max_results=2, max_retries=2)
        
        if papers:
            print(f"  ✅ Success: {len(papers)} papers retrieved")
            print(f"  Sample title: {papers[0]['title'][:60]}...")
        else:
            print(f"  ❌ Failed: 0 papers retrieved")
        
        import time
        time.sleep(2)  # Short delay between tests

def analyze_failed_patterns(results_file):
    """Analyze patterns in failed subfields"""
    if not os.path.exists(results_file):
        print(f"File {results_file} not found")
        return
    
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    failed_fields = []
    successful_fields = []
    
    for code, data in results.items():
        if data.get('count', 0) == 0:
            failed_fields.append(code)
        else:
            successful_fields.append(code)
    
    print(f"Analysis of {results_file}")
    print("=" * 50)
    print(f"Total subfields: {len(results)}")
    print(f"Successful: {len(successful_fields)} ({len(successful_fields)/len(results)*100:.1f}%)")
    print(f"Failed: {len(failed_fields)} ({len(failed_fields)/len(results)*100:.1f}%)")
    
    if failed_fields:
        print(f"\nFailed subfields:")
        fetcher = ArxivCSFetcher()
        for code in failed_fields:
            name = fetcher.cs_subfields.get(code, 'Unknown')
            print(f"  {code}: {name}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "test":
            quick_test_connection()
        elif sys.argv[1] == "analyze":
            if len(sys.argv) > 2:
                analyze_failed_patterns(sys.argv[2])
            else:
                print("Usage: python retry_failed.py analyze <results_file.json>")
        elif sys.argv[1] == "retry":
            if len(sys.argv) > 2:
                retry_failed_subfields(sys.argv[2])
            else:
                retry_failed_subfields()
        else:
            print("Usage:")
            print("  python retry_failed.py test              # Quick connection test")
            print("  python retry_failed.py analyze <file>    # Analyze failed patterns")
            print("  python retry_failed.py retry [file]      # Retry failed subfields")
    else:
        print("ArXiv CS Fetcher - Recovery Script")
        print("=" * 40)
        print("1. Quick connection test")
        print("2. Retry all subfields with enhanced settings")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            quick_test_connection()
        elif choice == "2":
            retry_failed_subfields()
        elif choice == "3":
            print("Goodbye!")
        else:
            print("Invalid choice") 