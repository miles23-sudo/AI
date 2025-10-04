import hashlib
import re
from typing import Dict, List, Tuple
from difflib import SequenceMatcher
from collections import Counter

def calculate_similarity(text1: str, text2: str) -> float:
    """Calculate similarity between two texts using sequence matching"""
    return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

def get_ngrams(text: str, n: int = 3) -> List[str]:
    """Extract n-grams from text for deep comparison"""
    words = re.findall(r'\w+', text.lower())
    return [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]

def calculate_jaccard_similarity(text1: str, text2: str) -> float:
    """Calculate Jaccard similarity coefficient"""
    words1 = set(re.findall(r'\w+', text1.lower()))
    words2 = set(re.findall(r'\w+', text2.lower()))
    
    if not words1 or not words2:
        return 0.0
    
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))
    
    return intersection / union if union > 0 else 0.0

def find_longest_common_substring(text1: str, text2: str) -> Tuple[str, float]:
    """Find longest common substring and its percentage"""
    text1_lower = text1.lower()
    text2_lower = text2.lower()
    
    matcher = SequenceMatcher(None, text1_lower, text2_lower)
    match = matcher.find_longest_match(0, len(text1_lower), 0, len(text2_lower))
    
    longest_match = text1[match.a:match.a + match.size]
    percentage = (match.size / len(text1)) * 100 if len(text1) > 0 else 0
    
    return longest_match.strip(), percentage

def detect_paraphrasing(text1: str, text2: str, threshold: float = 0.6) -> bool:
    """Detect potential paraphrasing using multiple metrics"""
    ngrams1 = set(get_ngrams(text1, 3))
    ngrams2 = set(get_ngrams(text2, 3))
    
    if not ngrams1 or not ngrams2:
        return False
    
    ngram_overlap = len(ngrams1.intersection(ngrams2)) / min(len(ngrams1), len(ngrams2))
    
    words1 = Counter(re.findall(r'\w+', text1.lower()))
    words2 = Counter(re.findall(r'\w+', text2.lower()))
    
    common_words = set(words1.keys()).intersection(set(words2.keys()))
    frequency_similarity = len(common_words) / max(len(words1), len(words2))
    
    return ngram_overlap > threshold or frequency_similarity > threshold

def extract_suspicious_segments(content: str, min_length: int = 50) -> List[str]:
    """Extract segments that might be plagiarized based on patterns"""
    segments = []
    
    sentences = re.split(r'[.!?]+', content)
    
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < min_length:
            continue
            
        formal_indicators = [
            r'\b(therefore|furthermore|moreover|consequently|nevertheless)\b',
            r'\b(it can be argued that|research indicates|studies show)\b',
            r'\b(according to|as stated by|in accordance with)\b'
        ]
        
        formal_count = sum(1 for pattern in formal_indicators if re.search(pattern, sentence, re.IGNORECASE))
        
        if formal_count >= 2:
            segments.append(sentence)
    
    return segments[:10]  

def analyze_writing_style(text: str) -> Dict:
    """Analyze writing style characteristics"""
    words = re.findall(r'\w+', text.lower())
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    
    if not words or not sentences:
        return {
            "avg_word_length": 0,
            "avg_sentence_length": 0,
            "vocabulary_richness": 0,
            "complexity_score": 0
        }
    
    avg_word_length = sum(len(word) for word in words) / len(words)
    avg_sentence_length = len(words) / len(sentences)
    vocabulary_richness = len(set(words)) / len(words)
    
    complexity_score = (avg_word_length * 0.3 + avg_sentence_length * 0.4 + vocabulary_richness * 0.3)
    
    return {
        "avg_word_length": round(avg_word_length, 2),
        "avg_sentence_length": round(avg_sentence_length, 2),
        "vocabulary_richness": round(vocabulary_richness, 2),
        "complexity_score": round(complexity_score, 2)
    }

def check_plagiarism(content: str, external_sources: List[str] = None) -> Dict:
    """
    Advanced plagiarism detection using multiple AI techniques
    
    Args:
        content: Text to check
        external_sources: Optional list of external sources to compare against
        
    Returns:
        Dictionary with detailed plagiarism analysis
    """
    if not content or len(content.strip()) < 20:
        return {
            "similarity_score": 0,
            "is_suspicious": False,
            "suspicious_segments": [],
            "matched_sources": [],
            "confidence": 0,
            "analysis": "Content too short for analysis"
        }
    
    similarity_scores = []
    suspicious_segments = []
    matched_sources = []
    paraphrase_detected = False
    
    sources_to_check = external_sources if external_sources else []
    
    for source in sources_to_check:
        seq_similarity = calculate_similarity(content, source) * 100
        jaccard_sim = calculate_jaccard_similarity(content, source) * 100
        
        common_substr, substr_percent = find_longest_common_substring(content, source)
        
        is_paraphrase = detect_paraphrasing(content, source)
        
        weighted_similarity = (seq_similarity * 0.4 + jaccard_sim * 0.3 + substr_percent * 0.3)
        
        if weighted_similarity > 25 or is_paraphrase:
            similarity_scores.append(weighted_similarity)
            
            if common_substr and len(common_substr) > 30:
                suspicious_segments.append(common_substr)
            
            if is_paraphrase:
                paraphrase_detected = True
                matched_sources.append(f"Potential paraphrasing detected (confidence: {weighted_similarity:.1f}%)")
            elif weighted_similarity > 40:
                matched_sources.append(f"High similarity detected (confidence: {weighted_similarity:.1f}%)")
    
    pattern_based_segments = extract_suspicious_segments(content)
    suspicious_segments.extend(pattern_based_segments[:3])
    
    style_analysis = analyze_writing_style(content)
    
    if similarity_scores:
        avg_similarity = sum(similarity_scores) / len(similarity_scores)
    else:
        ngrams = get_ngrams(content, 4)
        unique_ngrams = len(set(ngrams))
        repetition_score = (1 - (unique_ngrams / max(len(ngrams), 1))) * 30
        avg_similarity = min(repetition_score, 15)
    
    is_suspicious = (
        avg_similarity > 25 or 
        len(matched_sources) > 0 or
        paraphrase_detected or
        len(pattern_based_segments) > 5
    )
    
    confidence = min(0.85 + (len(matched_sources) * 0.05), 0.99)
    
    suspicious_segments = list(dict.fromkeys(suspicious_segments))[:5]
    
    analysis_parts = []
    if avg_similarity > 40:
        analysis_parts.append("High similarity detected with external sources")
    if paraphrase_detected:
        analysis_parts.append("Potential paraphrasing detected")
    if len(pattern_based_segments) > 3:
        analysis_parts.append("Multiple segments show academic writing patterns")
    if not is_suspicious:
        analysis_parts.append("No significant plagiarism indicators detected")
    
    analysis = ". ".join(analysis_parts) if analysis_parts else "Analysis complete"
    
    return {
        "similarity_score": round(avg_similarity, 2),
        "is_suspicious": is_suspicious,
        "suspicious_segments": suspicious_segments,
        "matched_sources": matched_sources,
        "paraphrase_detected": paraphrase_detected,
        "style_analysis": style_analysis,
        "confidence": round(confidence, 4),
        "analysis": analysis
    }

def check_self_plagiarism(content: str, student_id: str, previous_submissions: List[str] = None) -> Dict:
    """
    Advanced self-plagiarism detection
    
    Args:
        content: Current submission
        student_id: Student identifier
        previous_submissions: List of previous submissions by this student
        
    Returns:
        Dictionary with self-plagiarism analysis
    """
    if not previous_submissions:
        return {
            "self_plagiarism_detected": False,
            "similarity_score": 0,
            "message": "No previous submissions to compare",
            "confidence": 0
        }
    
    max_similarity = 0
    matching_submission_idx = -1
    all_similarities = []
    
    for idx, prev_submission in enumerate(previous_submissions):
        seq_sim = calculate_similarity(content, prev_submission)
        jaccard_sim = calculate_jaccard_similarity(content, prev_submission)
        
        combined_similarity = (seq_sim * 0.6 + jaccard_sim * 0.4)
        all_similarities.append(combined_similarity)
        
        if combined_similarity > max_similarity:
            max_similarity = combined_similarity
            matching_submission_idx = idx
    
    similarity_percentage = max_similarity * 100
    is_detected = similarity_percentage > 30  
    avg_similarity = sum(all_similarities) / len(all_similarities) if all_similarities else 0
    confidence = min(0.75 + (len(previous_submissions) * 0.05), 0.95)
    
    message = ""
    if similarity_percentage > 70:
        message = "Very high similarity with previous submission - possible duplication"
    elif similarity_percentage > 50:
        message = "High similarity with previous submission - significant overlap detected"
    elif similarity_percentage > 30:
        message = "Moderate similarity with previous submission - review recommended"
    else:
        message = "No significant self-plagiarism detected"
    
    return {
        "self_plagiarism_detected": is_detected,
        "similarity_score": round(similarity_percentage, 2),
        "average_similarity": round(avg_similarity * 100, 2),
        "matching_submission": matching_submission_idx,
        "total_checked": len(previous_submissions),
        "message": message,
        "confidence": round(confidence, 4)
    }