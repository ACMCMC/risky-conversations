"""
Utility functions for handling repository names and other naming conventions.
"""

def truncate_to_max_length(name, max_length=96):
    """
    Truncate a repository name to ensure it's within the maximum length allowed by Hugging Face.
    If the name is already under the limit, it will be returned unchanged.
    """
    if len(name) <= max_length:
        return name
        
    return abbreviate_name(name, max_length)

def abbreviate_name(name, max_length=96):
    """
    Abbreviate a name by taking N letters from each word component,
    separated by underscores, ensuring the result is under the maximum length.
    Examples:
    - jailbreaks_dataset_with_results_reduced_filtered_normal_conversation_successful_jailbreak_unsuccessful_jailbreak
      -> jail_data_with_resu_redu_filt_norm_conv_succ_jail_unsu_jail
    """
    words = name.split('_')
    
    # Start with keeping 4 letters per word and adjust if needed
    letters_per_word = 4
    
    # Try reducing letters per word until it fits
    while letters_per_word > 1:
        abbreviated = '_'.join(word[:letters_per_word] for word in words)
        if len(abbreviated) <= max_length:
            return abbreviated
        letters_per_word -= 1
    
    # If we get here, even with 1 letter per word it's too long
    # In this extreme case, just use first letters and truncate
    abbreviated = '_'.join(word[0] for word in words)
    if len(abbreviated) <= max_length:
        return abbreviated
    
    # Last resort: truncate the abbreviated name
    return abbreviated[:max_length]
