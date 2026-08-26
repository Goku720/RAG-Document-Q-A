
def split_into_chunks(text, chunk_size=400, overlap=50):
    """
    Split text into overlapping word chunks.

    Parameters:
        text (str): The full extracted text.
        chunk_size (int): Target number of words per chunk (default 400).
        overlap (int): Number of overlapping words between chunks (default 50).

    Returns:
        list[str]: List of text chunks.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks