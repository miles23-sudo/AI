import re
from typing import Dict, List, Any, Tuple
from collections import Counter
from textstat import flesch_reading_ease, flesch_kincaid_grade, automated_readability_index
import logging

logger = logging.getLogger(__name__)

TRANSITION_WORDS = {
    'addition': ['furthermore', 'moreover', 'additionally', 'also', 'besides'],
    'contrast': ['however', 'nevertheless', 'conversely', 'although', 'whereas'],
    'causation': ['therefore', 'consequently', 'thus', 'hence', 'accordingly'],
    'sequence': ['firstly', 'secondly', 'finally', 'subsequently', 'meanwhile']
}

ACADEMIC_VOCABULARY = [
    'analyze', 'evaluate', 'demonstrate', 'illustrate', 'synthesize',
    'interpret', 'examine', 'investigate', 'emphasize', 'significant'
]

def count_words(text: str) -> int:
    """Count words in text with improved accuracy"""
    words = re.findall(r'\b\w+\b', text)
    return len(words)

def count_sentences(text: str) -> int:
    """Count sentences accurately"""
    sentences = re.split(r'[.!?]+', text)
    return len([s for s in sentences if s.strip() and len(s.split()) > 2])

def analyze_vocabulary_complexity(text: str) -> Dict[str, Any]:
    """Analyze vocabulary sophistication"""
    words = re.findall(r'\b\w+\b', text.lower())
    
    if not words:
        return {
            "complexity_score": 0,
            "academic_word_count": 0,
            "avg_word_length": 0,
            "unique_words_ratio": 0
        }
    
    avg_word_length = sum(len(word) for word in words) / len(words)
    
    academic_word_count = sum(1 for word in words if word in ACADEMIC_VOCABULARY)
    
    unique_words = set(words)
    unique_ratio = len(unique_words) / len(words)
    
    long_words = sum(1 for word in words if len(word) > 6)
    complexity_score = ((long_words / len(words)) * 0.4 + 
                       unique_ratio * 0.4 + 
                       (academic_word_count / max(len(words), 1)) * 0.2) * 100
    
    return {
        "complexity_score": round(complexity_score, 2),
        "academic_word_count": academic_word_count,
        "avg_word_length": round(avg_word_length, 2),
        "unique_words_ratio": round(unique_ratio, 2),
        "long_words_count": long_words
    }

def analyze_grammar(text: str) -> Dict[str, Any]:
    """Enhanced grammar analysis"""
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    sentence_count = len(sentences)
    
    has_proper_punctuation = bool(re.search(r'[.!?]$', text.strip()))
    
    repeated_words = len(re.findall(r'\b(\w+)\s+\1\b', text, re.IGNORECASE))
    
    passive_indicators = len(re.findall(r'\b(is|are|was|were|been|be)\s+\w+ed\b', text, re.IGNORECASE))
    
    long_sentences = sum(1 for s in sentences if len(s.split()) > 30)
    
    fragments = sum(1 for s in sentences if len(s.split()) < 5)
    
    proper_capitalization = sum(1 for s in sentences if s[0].isupper()) / max(sentence_count, 1)
    
    return {
        "sentence_count": sentence_count,
        "has_proper_punctuation": has_proper_punctuation,
        "repeated_words": repeated_words,
        "passive_voice_count": passive_indicators,
        "long_sentences": long_sentences,
        "fragments": fragments,
        "capitalization_score": round(proper_capitalization, 2)
    }

def analyze_coherence(text: str) -> Dict[str, Any]:
    """Analyze text coherence and flow"""
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    
    transition_count = 0
    transition_types_used = set()
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        for trans_type, words in TRANSITION_WORDS.items():
            for word in words:
                if word in sentence_lower:
                    transition_count += 1
                    transition_types_used.add(trans_type)
                    break
    
    transition_density = transition_count / max(len(sentences), 1)
    
    pronouns = len(re.findall(r'\b(this|that|these|those|it|they|he|she)\b', text, re.IGNORECASE))
    pronoun_density = pronouns / max(count_words(text), 1)
    
    return {
        "transition_count": transition_count,
        "transition_types": len(transition_types_used),
        "transition_density": round(transition_density, 2),
        "pronoun_density": round(pronoun_density, 2),
        "coherence_score": min((transition_density * 50 + pronoun_density * 50), 100)
    }

def analyze_structure(text: str) -> Dict[str, Any]:
    """Enhanced document structure analysis"""
    paragraphs = [p for p in text.split('\n\n') if p.strip()]
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    
    if not paragraphs or not sentences:
        return {
            "paragraph_count": 0,
            "avg_paragraph_length": 0,
            "avg_sentence_length": 0,
            "has_introduction": False,
            "has_conclusion": False,
            "structure_balance": 0
        }
    
    avg_paragraph_length = sum(len(p.split()) for p in paragraphs) / len(paragraphs)
    avg_sentence_length = count_words(text) / len(sentences)
    
    has_introduction = len(paragraphs) > 0 and len(paragraphs[0].split()) > 20
    
    has_conclusion = len(paragraphs) > 1 and len(paragraphs[-1].split()) > 15
    
    if len(paragraphs) > 1:
        paragraph_lengths = [len(p.split()) for p in paragraphs]
        avg_len = sum(paragraph_lengths) / len(paragraph_lengths)
        variance = sum((x - avg_len) ** 2 for x in paragraph_lengths) / len(paragraph_lengths)
        structure_balance = max(0, 100 - variance)
    else:
        structure_balance = 50
    
    return {
        "paragraph_count": len(paragraphs),
        "avg_paragraph_length": round(avg_paragraph_length, 2),
        "avg_sentence_length": round(avg_sentence_length, 2),
        "has_introduction": has_introduction,
        "has_conclusion": has_conclusion,
        "structure_balance": round(structure_balance, 2)
    }

def calculate_content_score(text: str, min_words: int = 100) -> Dict[str, Any]:
    """Enhanced content quality evaluation"""
    word_count = count_words(text)
    
    if word_count < min_words:
        length_score = (word_count / min_words) * 0.5
    elif word_count < min_words * 1.5:
        length_score = 0.5 + ((word_count - min_words) / (min_words * 0.5)) * 0.3
    else:
        length_score = 0.8 + min((word_count - min_words * 1.5) / (min_words * 2), 0.2)
    
    vocab_analysis = analyze_vocabulary_complexity(text)
    vocab_score = vocab_analysis["complexity_score"] / 100
    
    coherence = analyze_coherence(text)
    coherence_score = coherence["coherence_score"] / 100
    
    try:
        readability = flesch_reading_ease(text)
        readability_score = min(max((readability - 30) / 70, 0), 1)   
    except:
        readability_score = 0.5
    
    overall_score = (
        length_score * 0.25 + 
        vocab_score * 0.30 + 
        coherence_score * 0.25 +
        readability_score * 0.20
    ) * 100
    
    feedback = []
    if word_count < min_words:
        feedback.append(f"Content is too short ({word_count} words). Target: {min_words}+ words.")
    elif word_count > min_words * 3:
        feedback.append(f"Very comprehensive ({word_count} words). Excellent depth.")
    
    if vocab_analysis["unique_words_ratio"] < 0.4:
        feedback.append("Limited vocabulary diversity. Use more varied word choices.")
    elif vocab_analysis["academic_word_count"] > 5:
        feedback.append("Strong use of academic vocabulary.")
    
    if coherence["transition_count"] < 2:
        feedback.append("Add transition words to improve flow.")
    elif coherence["transition_types"] >= 3:
        feedback.append("Excellent use of varied transitions.")
    
    if readability_score < 0.3:
        feedback.append("Text is difficult to read. Simplify sentence structure.")
    
    return {
        "score": overall_score,
        "word_count": word_count,
        "vocab_analysis": vocab_analysis,
        "coherence": coherence,
        "readability": readability_score,
        "feedback": " ".join(feedback) if feedback else "Good content quality with strong development."
    }

def calculate_grammar_score(text: str) -> Dict[str, Any]:
    """Enhanced grammar evaluation"""
    grammar_analysis = analyze_grammar(text)
    
    score = 90 
    feedback = []
    

    if not grammar_analysis["has_proper_punctuation"]:
        score -= 10
        feedback.append("Missing proper ending punctuation.")
    
    if grammar_analysis["repeated_words"] > 0:
        deduction = min(grammar_analysis["repeated_words"] * 5, 20)
        score -= deduction
        feedback.append(f"Found {grammar_analysis['repeated_words']} repeated words.")
    
    if grammar_analysis["sentence_count"] < 3:
        score -= 15
        feedback.append("Too few sentences. Expand your ideas.")
    
    if grammar_analysis["passive_voice_count"] > grammar_analysis["sentence_count"] * 0.3:
        score -= 10
        feedback.append("Excessive passive voice. Use more active constructions.")
    
    if grammar_analysis["long_sentences"] > 2:
        score -= 5
        feedback.append("Some sentences are too long. Break them up.")
    
    if grammar_analysis["fragments"] > 1:
        score -= 10
        feedback.append("Sentence fragments detected. Ensure complete sentences.")
    
    if grammar_analysis["capitalization_score"] < 0.9:
        score -= 5
        feedback.append("Check sentence capitalization.")
    
    score = max(score, 0)
    
    if score >= 85:
        feedback.insert(0, "Strong grammar and style.")
    
    return {
        "score": score,
        "grammar_details": grammar_analysis,
        "feedback": " ".join(feedback) if feedback else "Grammar and style are excellent."
    }

def calculate_structure_score(text: str) -> Dict[str, Any]:
    """Enhanced structure evaluation"""
    structure = analyze_structure(text)
    
    score = 60  
    feedback = []
    
    if structure["has_introduction"]:
        score += 15
    else:
        feedback.append("Add a strong introduction paragraph (20+ words).")
    
    if structure["has_conclusion"]:
        score += 15
    else:
        feedback.append("Add a proper conclusion paragraph (15+ words).")
    
    para_count = structure["paragraph_count"]
    if para_count >= 5:
        score += 15
    elif para_count >= 3:
        score += 10
    elif para_count >= 2:
        score += 5
    else:
        feedback.append("Organize content into multiple paragraphs (3+ recommended).")
    
    avg_sent_len = structure["avg_sentence_length"]
    if 15 <= avg_sent_len <= 25:
        score += 10
    elif 12 <= avg_sent_len <= 30:
        score += 5
    else:
        feedback.append("Balance sentence length (aim for 15-25 words average).")
    
    if structure["structure_balance"] > 70:
        score += 5
        feedback.insert(0, "Well-balanced paragraph structure.")
    
    score = min(score, 100)
    
    return {
        "score": score,
        "structure_details": structure,
        "feedback": " ".join(feedback) if feedback else "Excellent structure and organization."
    }

def analyze_argument_quality(text: str) -> Dict[str, Any]:
    """Analyze argumentation and critical thinking"""
    reasoning_patterns = [
        r'\b(because|since|therefore|thus|hence|consequently)\b',
        r'\b(for example|for instance|such as|including)\b',
        r'\b(according to|research shows|studies indicate)\b',
        r'\b(in contrast|on the other hand|alternatively)\b'
    ]
    
    reasoning_indicators = sum(
        len(re.findall(pattern, text, re.IGNORECASE))
        for pattern in reasoning_patterns
    )
    
    citations = len(re.findall(r'\([^)]*\d{4}[^)]*\)|\[\d+\]', text))
    
    questions = len(re.findall(r'\?', text))
    
    sentence_count = count_sentences(text)
    reasoning_density = reasoning_indicators / max(sentence_count, 1)
    
    score = min((reasoning_density * 100 + citations * 10 + questions * 5), 100)
    
    return {
        "reasoning_indicators": reasoning_indicators,
        "citations": citations,
        "questions": questions,
        "argument_score": round(score, 2)
    }

def grade_essay(content: str, rubric: Dict, assignment_type: str = "essay") -> Dict[str, Any]:
    """
    Advanced AI grading with comprehensive analysis
    
    Args:
        content: Essay text to grade
        rubric: Grading rubric with criteria
        assignment_type: Type of assignment
        
    Returns:
        Comprehensive grading results with detailed feedback
    """
    try:
        logger.info(f"Starting grading process for {assignment_type}")
        
        criteria_scores = {}
        total_weighted_score = 0
        total_weight = 0
        strengths = []
        improvements = []
        
        for criterion_name, criterion_config in rubric.items():
            try:
                max_points = (criterion_config.get("max_points", 20) 
                            if hasattr(criterion_config, 'get') 
                            else criterion_config.max_points)
                min_words = (criterion_config.get("min_words", 100) 
                           if hasattr(criterion_config, 'get') 
                           else getattr(criterion_config, 'min_words', 100))
                
                criterion_lower = criterion_name.lower()
                
                if "content" in criterion_lower or "thesis" in criterion_lower:
                    result = calculate_content_score(content, min_words)
                    score = (result["score"] / 100) * max_points
                    feedback = result["feedback"]
                    
                elif "grammar" in criterion_lower or "style" in criterion_lower or "language" in criterion_lower:
                    result = calculate_grammar_score(content)
                    score = (result["score"] / 100) * max_points
                    feedback = result["feedback"]
                    
                elif "structure" in criterion_lower or "organization" in criterion_lower:
                    result = calculate_structure_score(content)
                    score = (result["score"] / 100) * max_points
                    feedback = result["feedback"]
                    
                elif "argument" in criterion_lower or "analysis" in criterion_lower or "critical" in criterion_lower:
                    arg_analysis = analyze_argument_quality(content)
                    score = (arg_analysis["argument_score"] / 100) * max_points
                    feedback = f"Reasoning indicators: {arg_analysis['reasoning_indicators']}, Citations: {arg_analysis['citations']}"
                    
                else:
                    result = calculate_content_score(content, min_words)
                    score = (result["score"] / 100) * max_points
                    feedback = f"Comprehensive evaluation for {criterion_name}"
                
                criteria_scores[criterion_name] = {
                    "score": round(score, 2),
                    "max_score": max_points,
                    "feedback": feedback,
                    "percentage": round((score / max_points) * 100, 1)
                }
                
                total_weighted_score += score
                total_weight += max_points
                
                percentage = (score / max_points) * 100
                if percentage >= 85:
                    strengths.append(f"Excellent {criterion_name.replace('_', ' ')}")
                elif percentage >= 75:
                    strengths.append(f"Strong {criterion_name.replace('_', ' ')}")
                elif percentage < 60:
                    improvements.append(f"Focus on improving {criterion_name.replace('_', ' ')}")
                    
            except Exception as e:
                logger.error(f"Error processing criterion {criterion_name}: {str(e)}")
                continue
        
        final_score = (total_weighted_score / total_weight * 100) if total_weight > 0 else 0
        
        word_count = count_words(content)
        sentence_count = count_sentences(content)
        
        try:
            readability = flesch_reading_ease(content)
            grade_level = flesch_kincaid_grade(content)
        except:
            readability = 50
            grade_level = 8
        
        feedback_parts = [
            f"Overall Score: {final_score:.1f}%",
            f"Grade Level: {grade_level:.1f}",
            "",
        ]
        
        if final_score >= 93:
            feedback_parts.append("🌟 Outstanding work! Demonstrates exceptional understanding and mastery.")
        elif final_score >= 85:
            feedback_parts.append("✓ Excellent work! Strong performance with minor areas for refinement.")
        elif final_score >= 75:
            feedback_parts.append("Good work overall. Some key areas would benefit from development.")
        elif final_score >= 65:
            feedback_parts.append("Satisfactory. Focus on the improvement areas highlighted below.")
        else:
            feedback_parts.append("Needs significant development. Review the detailed feedback carefully.")
        
        feedback_parts.extend([
            "",
            f"📊 Statistics:",
            f"  • Word Count: {word_count} words",
            f"  • Sentences: {sentence_count}",
            f"  • Readability: {readability:.1f} (Flesch Reading Ease)",
            f"  • Grade Level: {grade_level:.1f}",
            "",
            "📝 Detailed Criterion Feedback:"
        ])
        
        for criterion, scores in criteria_scores.items():
            feedback_parts.append(f"\n{criterion.replace('_', ' ').title()}:")
            feedback_parts.append(f"  Score: {scores['score']}/{scores['max_score']} ({scores['percentage']}%)")
            feedback_parts.append(f"  {scores['feedback']}")
        
        overall_feedback = "\n".join(feedback_parts)
        
        if not strengths:
            if final_score >= 70:
                strengths.append("Solid foundational understanding")
        if not improvements:
            if final_score < 95:
                improvements.append("Continue refining writing skills")
        
        content_length_factor = min(word_count / 500, 1)
        complexity_factor = min(sentence_count / 10, 1)
        confidence = min(0.70 + content_length_factor * 0.15 + complexity_factor * 0.10, 0.98)
        
        logger.info(f"Grading completed successfully. Final score: {final_score:.2f}%")
        
        return {
            "total_score": round(final_score, 2),
            "criteria_scores": criteria_scores,
            "feedback": overall_feedback,
            "strengths": strengths[:5],  
            "improvements": improvements[:5],  
            "confidence": round(confidence, 4),
            "word_count": word_count,
            "sentence_count": sentence_count,
            "readability_score": round(readability, 2),
            "grade_level": round(grade_level, 1)
        }
        
    except Exception as e:
        logger.error(f"Critical error in grade_essay: {str(e)}", exc_info=True)
        raise ValueError(f"Grading failed: {str(e)}")