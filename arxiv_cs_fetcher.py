#!/usr/bin/env python3
"""
ArXiv Computer Science Abstract Fetcher

This script fetches the latest 100 abstracts from each Computer Science subfield in arXiv.
It uses the arXiv API to retrieve paper metadata including titles, authors, abstracts, and other details.
"""

import requests
import xml.etree.ElementTree as ET
import time
import csv
import json
from datetime import datetime
import os
from typing import List, Dict, Any
import urllib.parse

class ArxivCSFetcher:
    def __init__(self):
        self.base_url = "http://export.arxiv.org/api/query"
        self.namespace = {'arxiv': 'http://www.w3.org/2005/Atom'}
        
        # ArXiv Computer Science subfields with their codes
        self.cs_subfields = {
            'cs.AI': 'Artificial Intelligence',
            'cs.CL': 'Computation and Language',
            'cs.CC': 'Computational Complexity',
            'cs.CE': 'Computational Engineering, Finance, and Science',
            'cs.CG': 'Computational Geometry',
            'cs.GT': 'Computer Science and Game Theory',
            'cs.CV': 'Computer Vision and Pattern Recognition',
            'cs.CY': 'Computers and Society',
            'cs.CR': 'Cryptography and Security',
            'cs.DS': 'Data Structures and Algorithms',
            'cs.DB': 'Databases',
            'cs.DL': 'Digital Libraries',
            'cs.DM': 'Discrete Mathematics',
            'cs.DC': 'Distributed, Parallel, and Cluster Computing',
            'cs.ET': 'Emerging Technologies',
            'cs.FL': 'Formal Languages and Automata Theory',
            'cs.GL': 'General Literature',
            'cs.GR': 'Graphics',
            'cs.AR': 'Hardware Architecture',
            'cs.HC': 'Human-Computer Interaction',
            'cs.IR': 'Information Retrieval',
            'cs.IT': 'Information Theory',
            'cs.LO': 'Logic in Computer Science',
            'cs.LG': 'Machine Learning',
            'cs.MS': 'Mathematical Software',
            'cs.MA': 'Multiagent Systems',
            'cs.MM': 'Multimedia',
            'cs.NI': 'Networking and Internet Architecture',
            'cs.NE': 'Neural and Evolutionary Computing',
            'cs.NA': 'Numerical Analysis',
            'cs.OS': 'Operating Systems',
            'cs.OH': 'Other Computer Science',
            'cs.PF': 'Performance',
            'cs.PL': 'Programming Languages',
            'cs.RO': 'Robotics',
            'cs.SI': 'Social and Information Networks',
            'cs.SE': 'Software Engineering',
            'cs.SD': 'Sound',
            'cs.SC': 'Symbolic Computation',
            'cs.SY': 'Systems and Control'
        }
        
        # Mapping from arXiv codes to snake_case subfield names
        self.arxiv_to_snake_case = {
            'cs.AI': 'artificial_intelligence',
            'cs.CL': 'computation_and_language',
            'cs.CC': 'computational_complexity',
            'cs.CE': 'computational_engineering_finance_and_science',
            'cs.CG': 'computational_geometry',
            'cs.GT': 'computer_science_and_game_theory',
            'cs.CV': 'computer_vision_and_pattern_recognition',
            'cs.CY': 'computers_and_society',
            'cs.CR': 'cryptography_and_security',
            'cs.DS': 'data_structures_and_algorithms',
            'cs.DB': 'databases',
            'cs.DL': 'digital_libraries',
            'cs.DM': 'discrete_mathematics',
            'cs.DC': 'distributed_parallel_and_cluster_computing',
            'cs.ET': 'emerging_technologies',
            'cs.FL': 'formal_languages_and_automata_theory',
            'cs.GL': 'general_literature',
            'cs.GR': 'graphics',
            'cs.AR': 'hardware_architecture',
            'cs.HC': 'human_computer_interaction',
            'cs.IR': 'information_retrieval',
            'cs.IT': 'information_theory',
            'cs.LO': 'logic_in_computer_science',
            'cs.LG': 'machine_learning',
            'cs.MS': 'mathematical_software',
            'cs.MA': 'multiagent_systems',
            'cs.MM': 'multimedia',
            'cs.NI': 'networking_and_internet_architecture',
            'cs.NE': 'neural_and_evolutionary_computing',
            'cs.NA': 'numerical_analysis',
            'cs.OS': 'operating_systems',
            'cs.OH': 'other_computer_science',
            'cs.PF': 'performance',
            'cs.PL': 'programming_languages',
            'cs.RO': 'robotics',
            'cs.SI': 'social_and_information_networks',
            'cs.SE': 'software_engineering',
            'cs.SD': 'sound',
            'cs.SC': 'symbolic_computation',
            'cs.SY': 'systems_and_control'
        }
        
        # Discipline mapping for each subfield
        self.subfield_to_discipline = {
            'artificial_intelligence': 'computer_science',
            'computation_and_language': 'computer_science',
            'computational_complexity': 'computer_science',
            'computational_engineering_finance_and_science': 'computer_science',
            'computational_geometry': 'computer_science',
            'computer_science_and_game_theory': 'computer_science',
            'computer_vision_and_pattern_recognition': 'computer_science',
            'computers_and_society': 'information_systems',
            'cryptography_and_security': 'computer_science',
            'data_structures_and_algorithms': 'computer_science',
            'databases': 'information_systems',
            'digital_libraries': 'information_systems',
            'discrete_mathematics': 'computer_science',
            'distributed_parallel_and_cluster_computing': 'computer_engineering',
            'emerging_technologies': 'information_technology',
            'formal_languages_and_automata_theory': 'computer_science',
            'general_literature': 'computer_science',
            'graphics': 'computer_science',
            'hardware_architecture': 'computer_engineering',
            'human_computer_interaction': 'computer_science',
            'information_retrieval': 'information_systems',
            'information_theory': 'computer_science',
            'logic_in_computer_science': 'computer_science',
            'machine_learning': 'computer_science',
            'mathematical_software': 'computer_science',
            'multiagent_systems': 'computer_science',
            'multimedia': 'information_technology',
            'networking_and_internet_architecture': 'computer_engineering',
            'neural_and_evolutionary_computing': 'computer_science',
            'numerical_analysis': 'computer_science',
            'operating_systems': 'information_technology',
            'other_computer_science': 'computer_science',
            'performance': 'computer_engineering',
            'programming_languages': 'computer_science',
            'robotics': 'computer_engineering',
            'social_and_information_networks': 'information_systems',
            'software_engineering': 'software_engineering',
            'sound': 'information_technology',
            'symbolic_computation': 'computer_science',
            'systems_and_control': 'computer_engineering'
        }
        
        # Readable names for subfields
        self.subfield_to_readable = {
            'artificial_intelligence': 'Artificial Intelligence',
            'computation_and_language': 'Computation and Language',
            'computational_complexity': 'Computational Complexity',
            'computational_engineering_finance_and_science': 'Computational Engineering, Finance, and Science',
            'computational_geometry': 'Computational Geometry',
            'computer_science_and_game_theory': 'Computer Science and Game Theory',
            'computer_vision_and_pattern_recognition': 'Computer Vision and Pattern Recognition',
            'computers_and_society': 'Computers and Society',
            'cryptography_and_security': 'Cryptography and Security',
            'data_structures_and_algorithms': 'Data Structures and Algorithms',
            'databases': 'Databases',
            'digital_libraries': 'Digital Libraries',
            'discrete_mathematics': 'Discrete Mathematics',
            'distributed_parallel_and_cluster_computing': 'Distributed, Parallel, and Cluster Computing',
            'emerging_technologies': 'Emerging Technologies',
            'formal_languages_and_automata_theory': 'Formal Languages and Automata Theory',
            'general_literature': 'General Literature',
            'graphics': 'Graphics',
            'hardware_architecture': 'Hardware Architecture',
            'human_computer_interaction': 'Human-Computer Interaction',
            'information_retrieval': 'Information Retrieval',
            'information_theory': 'Information Theory',
            'logic_in_computer_science': 'Logic in Computer Science',
            'machine_learning': 'Machine Learning',
            'mathematical_software': 'Mathematical Software',
            'multiagent_systems': 'Multiagent Systems',
            'multimedia': 'Multimedia',
            'networking_and_internet_architecture': 'Networking and Internet Architecture',
            'neural_and_evolutionary_computing': 'Neural and Evolutionary Computing',
            'numerical_analysis': 'Numerical Analysis',
            'operating_systems': 'Operating Systems',
            'other_computer_science': 'Other Computer Science',
            'performance': 'Performance',
            'programming_languages': 'Programming Languages',
            'robotics': 'Robotics',
            'social_and_information_networks': 'Social and Information Networks',
            'software_engineering': 'Software Engineering',
            'sound': 'Sound',
            'symbolic_computation': 'Symbolic Computation',
            'systems_and_control': 'Systems and Control'
        }
        
        # Readable names for disciplines
        self.discipline_to_readable = {
            'computer_science': 'Computer Science',
            'computer_engineering': 'Computer Engineering',
            'information_systems': 'Information Systems',
            'information_technology': 'Information Technology',
            'software_engineering': 'Software Engineering'
        }
        
        self.results = {}
        
    def fetch_abstracts(self, subfield_code: str, max_results: int = 100, max_retries: int = 3) -> List[Dict[str, Any]]:
        """
        Fetch abstracts from arXiv for a specific subfield.
        
        Args:
            subfield_code: The arXiv subfield code (e.g., 'cs.AI')
            max_results: Maximum number of results to fetch (default: 100)
            
        Returns:
            List of dictionaries containing paper information
        """
        query = f"cat:{subfield_code}"
        params = {
            'search_query': query,
            'start': 0,
            'max_results': max_results,
            'sortBy': 'submittedDate',
            'sortOrder': 'descending'
        }
        
        # Create session for better connection management
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'arxiv-research-fetcher/1.0 (educational-research)',
            'Accept': 'application/atom+xml',
            'Connection': 'close'
        })
        
        # Configure retry strategy
        from requests.adapters import HTTPAdapter
        from requests.packages.urllib3.util.retry import Retry
        
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=2,
            status_forcelist=[500, 502, 503, 504, 520, 521, 522, 523, 524],
            allowed_methods=["GET"]
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        for attempt in range(max_retries + 1):
            try:
                if attempt > 0:
                    print(f"  → Attempt {attempt + 1}/{max_retries + 1}")
                
                response = session.get(self.base_url, params=params, timeout=30)
                response.raise_for_status()
                
                papers = self._parse_xml_response(response.text, subfield_code)
                session.close()
                return papers
                
            except requests.exceptions.ConnectionError as e:
                print(f"  → Connection error: {str(e)[:100]}...")
                if attempt < max_retries:
                    wait_time = (2 ** attempt) + 1  # Exponential backoff: 2, 5, 9 seconds
                    print(f"  → Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"  → Max retries exceeded for {subfield_code}")
                    
            except requests.exceptions.Timeout as e:
                print(f"  → Timeout error: {e}")
                if attempt < max_retries:
                    wait_time = 5 + attempt * 3  # 5, 8, 11 seconds
                    print(f"  → Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"  → Max retries exceeded for {subfield_code}")
                    
            except requests.HTTPError as e:
                print(f"  → HTTP error: {e}")
                if e.response.status_code in [429, 503]:  # Rate limiting or service unavailable
                    if attempt < max_retries:
                        wait_time = 10 + attempt * 5  # Longer wait for rate limiting
                        print(f"  → Rate limited. Waiting {wait_time} seconds...")
                        time.sleep(wait_time)
                    else:
                        print(f"  → Max retries exceeded for {subfield_code}")
                else:
                    break  # Don't retry for other HTTP errors
                    
            except requests.RequestException as e:
                print(f"  → Request error: {e}")
                if attempt < max_retries:
                    wait_time = 3 + attempt * 2
                    print(f"  → Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"  → Max retries exceeded for {subfield_code}")
                    
            except Exception as e:
                print(f"  → Unexpected error: {e}")
                break
        
        session.close()
        print(f"Error fetching data for {subfield_code}: All retry attempts failed")
        return []
    
    def _parse_xml_response(self, xml_content: str, subfield_code: str) -> List[Dict[str, Any]]:
        """
        Parse XML response from arXiv API.
        
        Args:
            xml_content: XML response from arXiv API
            subfield_code: The subfield code for reference
            
        Returns:
            List of parsed paper information
        """
        root = ET.fromstring(xml_content)
        papers = []
        
        # Define proper namespaces for arXiv API
        namespaces = {
            'atom': 'http://www.w3.org/2005/Atom',
            'arxiv': 'http://arxiv.org/schemas/atom'
        }
        
        # Find all entry elements using the correct namespace
        entries = root.findall('atom:entry', namespaces)
        
        for entry in entries:
            paper = {}
            
            # Basic information
            id_elem = entry.find('atom:id', namespaces)
            paper['id'] = id_elem.text if id_elem is not None else ''
            
            title_elem = entry.find('atom:title', namespaces)
            paper['title'] = title_elem.text.strip().replace('\n', ' ') if title_elem is not None else ''
            
            summary_elem = entry.find('atom:summary', namespaces)
            paper['summary'] = summary_elem.text.strip().replace('\n', ' ') if summary_elem is not None else ''
            
            # Authors
            authors = []
            for author in entry.findall('atom:author', namespaces):
                name_elem = author.find('atom:name', namespaces)
                if name_elem is not None:
                    authors.append(name_elem.text)
            paper['authors'] = authors
            
            # Dates
            published_elem = entry.find('atom:published', namespaces)
            paper['published'] = published_elem.text if published_elem is not None else ''
            
            updated_elem = entry.find('atom:updated', namespaces)
            paper['updated'] = updated_elem.text if updated_elem is not None else ''
            
            # Categories
            categories = []
            for category in entry.findall('atom:category', namespaces):
                term = category.get('term')
                if term:
                    categories.append(term)
            paper['categories'] = categories
            
            # Links
            paper['pdf_url'] = ''
            paper['abs_url'] = ''
            for link in entry.findall('atom:link', namespaces):
                if link.get('title') == 'pdf':
                    paper['pdf_url'] = link.get('href', '')
                elif link.get('rel') == 'alternate':
                    paper['abs_url'] = link.get('href', '')
            
            # Additional metadata
            paper['subfield_code'] = subfield_code  # Query subfield (for reference)
            paper['subfield_name'] = self.cs_subfields.get(subfield_code, 'Unknown')
            
            # Map ALL CS categories for this paper
            cs_categories = [cat for cat in categories if cat in self.cs_subfields]
            
            # Create mappings for all CS categories
            paper['cs_categories'] = cs_categories
            paper['cs_subfield_names'] = [self.cs_subfields.get(cat, 'Unknown') for cat in cs_categories]
            
            # Snake case mappings for all CS categories
            snake_case_subfields = [self.arxiv_to_snake_case.get(cat, 'unknown') for cat in cs_categories]
            paper['subfields_snake_case'] = snake_case_subfields
            paper['subfields_readable'] = [self.subfield_to_readable.get(sf, 'Unknown') for sf in snake_case_subfields]
            
            # Discipline mappings for all CS categories
            disciplines = [self.subfield_to_discipline.get(sf, 'unknown') for sf in snake_case_subfields]
            paper['disciplines'] = list(set(disciplines))  # Remove duplicates
            paper['disciplines_readable'] = [self.discipline_to_readable.get(d, 'Unknown') for d in paper['disciplines']]
            
            # For backward compatibility, also include single values (using the query subfield)
            query_snake_case = self.arxiv_to_snake_case.get(subfield_code, 'unknown')
            paper['subfield_snake_case'] = query_snake_case
            paper['subfield_readable'] = self.subfield_to_readable.get(query_snake_case, 'Unknown')
            paper['discipline'] = self.subfield_to_discipline.get(query_snake_case, 'unknown')
            paper['discipline_readable'] = self.discipline_to_readable.get(paper['discipline'], 'Unknown')
            
            papers.append(paper)
        
        return papers
    
    def fetch_all_subfields(self, max_results_per_field: int = 100):
        """
        Fetch abstracts from all CS subfields.
        
        Args:
            max_results_per_field: Number of abstracts to fetch per subfield
        """
        print(f"Starting to fetch {max_results_per_field} abstracts from {len(self.cs_subfields)} CS subfields...")
        print("Using enhanced retry logic and connection management...")
        
        successful_fetches = 0
        failed_fetches = 0
        
        for i, (code, name) in enumerate(self.cs_subfields.items(), 1):
            print(f"Fetching {code} ({name}) - {i}/{len(self.cs_subfields)}")
            
            abstracts = self.fetch_abstracts(code, max_results_per_field, max_retries=3)
            
            if abstracts:
                successful_fetches += 1
                print(f"  → Retrieved {len(abstracts)} papers")
            else:
                failed_fetches += 1
                print(f"  → Retrieved 0 papers (failed)")
            
            self.results[code] = {
                'name': name,
                'count': len(abstracts),
                'papers': abstracts
            }
            
            # Enhanced rate limiting - be respectful to arXiv servers
            if i < len(self.cs_subfields):
                # Longer delay to prevent connection issues, especially after failures
                delay = 3 if abstracts else 6  # Longer delay after failures
                print(f"  → Waiting {delay} seconds...")
                time.sleep(delay)
        
        print(f"\nCompleted! Successful: {successful_fetches}, Failed: {failed_fetches}")
        print(f"Total papers fetched: {sum(len(data['papers']) for data in self.results.values())}")
        if failed_fetches > 0:
            print("Note: Failed fetches may be due to network issues or temporary arXiv unavailability.")
            print("You can try running the script again to retry failed subfields.")
    
    def save_to_json(self, filename: str = None):
        """Save results to JSON file."""
        if filename is None:
            filename = f"arxiv_cs_abstracts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {filename}")
    
    def save_to_csv(self, filename: str = None):
        """Save results to CSV file."""
        if filename is None:
            filename = f"arxiv_cs_abstracts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
                        # Write header
            writer.writerow([
                'ID', 'Title', 'Authors', 'Abstract', 'Published', 'Updated',
                'All_Categories', 'CS_Categories', 'CS_Subfield_Names', 'PDF_URL', 'Abstract_URL', 
                'Query_Subfield_Code', 'Query_Subfield_Name', 'Query_Subfield_Snake_Case', 
                'Query_Subfield_Readable', 'Query_Discipline', 'Query_Discipline_Readable',
                'All_Subfields_Snake_Case', 'All_Subfields_Readable', 'All_Disciplines', 'All_Disciplines_Readable'
            ])
            
            # Write data
            for subfield_data in self.results.values():
                for paper in subfield_data['papers']:
                    writer.writerow([
                        paper.get('id', ''),
                        paper.get('title', ''),
                        '; '.join(paper.get('authors', [])),
                        paper.get('summary', ''),
                        paper.get('published', ''),
                        paper.get('updated', ''),
                        '; '.join(paper.get('categories', [])),
                        '; '.join(paper.get('cs_categories', [])),
                        '; '.join(paper.get('cs_subfield_names', [])),
                        paper.get('pdf_url', ''),
                        paper.get('abs_url', ''),
                        paper.get('subfield_code', ''),
                        paper.get('subfield_name', ''),
                        paper.get('subfield_snake_case', ''),
                        paper.get('subfield_readable', ''),
                        paper.get('discipline', ''),
                        paper.get('discipline_readable', ''),
                        '; '.join(paper.get('subfields_snake_case', [])),
                        '; '.join(paper.get('subfields_readable', [])),
                        '; '.join(paper.get('disciplines', [])),
                        '; '.join(paper.get('disciplines_readable', []))
                    ])
        
        print(f"Results saved to {filename}")
    
    def print_summary(self):
        """Print a summary of fetched data."""
        print("\n" + "="*90)
        print("FETCH SUMMARY")
        print("="*90)
        
        total_papers = 0
        discipline_counts = {}
        
        for code, data in self.results.items():
            # Get discipline info from first paper if available
            discipline = 'unknown'
            discipline_readable = 'Unknown'
            if data['papers']:
                discipline = data['papers'][0].get('discipline', 'unknown')
                discipline_readable = data['papers'][0].get('discipline_readable', 'Unknown')
            
            print(f"{code:8} | {data['name']:35} | {discipline_readable:20} | {data['count']:3} papers")
            total_papers += data['count']
            discipline_counts[discipline_readable] = discipline_counts.get(discipline_readable, 0) + data['count']
        
        print("-"*90)
        print(f"Total: {total_papers} papers from {len(self.results)} subfields")
        print("\nPapers by Discipline:")
        for discipline, count in sorted(discipline_counts.items()):
            print(f"  {discipline}: {count} papers")
        print("="*90)
    
    def get_sample_abstracts(self, subfield_code: str, num_samples: int = 3):
        """Print sample abstracts from a specific subfield."""
        if subfield_code not in self.results:
            print(f"No data found for {subfield_code}")
            return
        
        papers = self.results[subfield_code]['papers'][:num_samples]
        
        print(f"\nSample abstracts from {subfield_code} ({self.results[subfield_code]['name']}):")
        print("-" * 80)
        
        for i, paper in enumerate(papers, 1):
            print(f"\n{i}. {paper['title']}")
            print(f"Authors: {', '.join(paper['authors'][:3])}{'...' if len(paper['authors']) > 3 else ''}")
            print(f"Published: {paper['published'][:10]}")
            print(f"Abstract: {paper['summary'][:300]}{'...' if len(paper['summary']) > 300 else ''}")
            print("-" * 40)


def main():
    """Main function to run the arXiv fetcher."""
    print("ArXiv Computer Science Abstract Fetcher")
    print("="*50)
    
    # Initialize fetcher
    fetcher = ArxivCSFetcher()
    
    # Fetch abstracts from all subfields
    fetcher.fetch_all_subfields(max_results_per_field=100)
    
    # Print summary
    fetcher.print_summary()
    
    # Save results
    fetcher.save_to_json()
    fetcher.save_to_csv()
    
    # Show sample abstracts from a few fields
    sample_fields = ['cs.AI', 'cs.LG', 'cs.CV']
    for field in sample_fields:
        if field in fetcher.results:
            fetcher.get_sample_abstracts(field, 2)


if __name__ == "__main__":
    main() 