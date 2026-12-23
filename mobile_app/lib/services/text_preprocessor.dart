/// Character-for-character mirror of `src/text_preprocess.py` so offline
/// Flutter TFLite inference matches the Colab/Python Keras model identically.
library;

class TextPreprocessor {
  static const Map<String, String> _trUpperToLower = {
    'İ': 'i',
    'I': 'ı',
    'Ş': 'ş',
    'Ğ': 'ğ',
    'Ü': 'ü',
    'Ö': 'ö',
    'Ç': 'ç',
  };

  static const Map<String, String> _emojiTokenMap = {
    '👍': ' emoji_thumbs_up ',
    '👎': ' emoji_thumbs_down ',
    '❤': ' emoji_heart ',
    '❤️': ' emoji_heart ',
    '😍': ' emoji_heart_eyes ',
    '🥰': ' emoji_love ',
    '🔥': ' emoji_fire ',
    '💯': ' emoji_hundred ',
    '👏': ' emoji_clap ',
    '⭐': ' emoji_star ',
    '🌟': ' emoji_star ',
    '🤩': ' emoji_star_eyes ',
    '😊': ' emoji_smile ',
    '😁': ' emoji_grin ',
    '😀': ' emoji_grin ',
    '😄': ' emoji_smile ',
    '😎': ' emoji_cool ',
    '🙏': ' emoji_pray ',
    '👌': ' emoji_ok ',
    '🎉': ' emoji_party ',
    '🤣': ' emoji_rofl ',
    '😂': ' emoji_laugh ',
    '😭': ' emoji_sob ',
    '😢': ' emoji_cry ',
    '😞': ' emoji_disappointed ',
    '😔': ' emoji_sad ',
    '😡': ' emoji_angry ',
    '🤬': ' emoji_curse ',
    '🤮': ' emoji_vomit ',
    '🤢': ' emoji_nauseated ',
    '💩': ' emoji_poop ',
    '😴': ' emoji_sleep ',
    '🥱': ' emoji_yawn ',
    '😐': ' emoji_neutral ',
    '😒': ' emoji_unamused ',
    '🙄': ' emoji_eye_roll ',
    '🤡': ' emoji_clown ',
    '💀': ' emoji_skull ',
    '🤦': ' emoji_facepalm ',
    '🤷': ' emoji_shrug ',
    '💔': ' emoji_broken_heart ',
    '😤': ' emoji_frustrated ',
    '😬': ' emoji_cringe ',
    '🫠': ' emoji_melt ',
  };

  static final List<String> _sortedEmojiKeys = (_emojiTokenMap.keys.toList()
    ..sort((a, b) => b.length.compareTo(a.length)));

  static final List<(RegExp, String)> _emoticonPatterns = [
    (RegExp(r"(?<![A-Za-z0-9_])(?:[:;=][-']?[)D\]pP]+)(?![A-Za-z0-9_])"), ' emoji_smile '),
    (RegExp(r"(?<![A-Za-z0-9_])(?:[:;=][-']?[(/\[]+)(?![A-Za-z0-9_])"), ' emoji_sad '),
    (RegExp(r"(?<![A-Za-z0-9_])<3(?![A-Za-z0-9_])"), ' emoji_heart '),
  ];

  static const Set<String> _trChars = {
    'ç', 'ğ', 'ı', 'ö', 'ş', 'ü', 'Ç', 'Ğ', 'İ', 'Ö', 'Ş', 'Ü'
  };

  static const Set<String> _trStopHints = {
    'bir', 've', 'bu', 'çok', 'cok', 'film', 'filmi', 'filmin', 'güzel', 'guzel',
    'kötü', 'kotu', 'ama', 'değil', 'degil', 'hiç', 'hic', 'daha', 'gibi', 'ile',
    'için', 'icin', 'olan', 'olmuş', 'olmus', 'bence', 'gerçekten', 'gercekten',
    'izledim', 'izleyin', 'izlemeyin', 'zaman', 'kadar', 'sadece', 'berbat',
    'harika', 'mükemmel', 'mukemmel', 'fena', 'sıkıcı', 'sikici', 'senaryo',
    'oyunculuk', 'yönetmen', 'yonetmen', 'olarak', 'de', 'da', 'mi', 'mı', 'mu',
    'mü', 'ben', 'sen', 'biz', 'yine', 'bile', 'en', 'ne',
  };

  static const Set<String> _enStopHints = {
    'the', 'and', 'is', 'was', 'are', 'were', 'this', 'that', 'movie', 'film',
    'with', 'for', 'not', 'but', 'you', 'have', 'from', 'they', 'it', 'its',
    'very', 'good', 'bad', 'great', 'boring', 'acting', 'story', 'watch',
    'would', 'could', 'there', 'about', 'what', 'when', 'who', 'all', 'one',
    'like', 'just', 'really', 'best', 'worst', 'dont', "don't", "didn't",
  };

  static final RegExp _brRe = RegExp(r'<\s*br\s*/?\s*>', caseSensitive: false);
  static final RegExp _tagRe = RegExp(r'<[^>]+>');
  static final RegExp _urlRe = RegExp(r'https?://\S+|www\.\S+', caseSensitive: false);
  static final RegExp _mentionRe = RegExp(r'@\w+');
  static final RegExp _wordDetectRe = RegExp(r"[a-zçğıöşü']+");
  static final RegExp _repeatCharRe = RegExp(r'(.)\1{2,}');
  static final RegExp _punctKeepRe = RegExp(r'([!?])');
  static final RegExp _allowedRe = RegExp(r"[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ_\s!?']");
  static final RegExp _multiSpaceRe = RegExp(r'\s+');

  static String _applyTrLower(String s) {
    final buf = StringBuffer();
    for (final ch in s.runes) {
      final c = String.fromCharCode(ch);
      buf.write(_trUpperToLower[c] ?? c);
    }
    return buf.toString().toLowerCase().replaceAll('\u0307', '');
  }

  static String detectLanguage(String text) {
    if (text.trim().isEmpty) return 'unknown';
    var trCharCount = 0;
    for (final r in text.runes) {
      if (_trChars.contains(String.fromCharCode(r))) {
        trCharCount++;
      }
    }
    final lowered = _applyTrLower(text);
    final words = _wordDetectRe.allMatches(lowered).map((m) => m.group(0)!).toList();
    if (words.isEmpty) return 'unknown';

    var trHits = 0;
    var enHits = 0;
    for (final w in words) {
      if (_trStopHints.contains(w)) trHits++;
      if (_enStopHints.contains(w)) enHits++;
    }

    if (trCharCount >= 1 && trHits >= enHits) {
      if (enHits >= 2 && enHits >= trHits * 0.6) return 'mixed';
      return 'tr';
    }
    if (trHits > 0 && enHits > 0 && (trHits - enHits).abs() <= 1) {
      return 'mixed';
    }
    if (trHits > enHits) return 'tr';
    if (enHits > trHits) return 'en';
    if (trCharCount >= 1) return 'tr';
    return 'en';
  }

  static String turkishLower(String text, {String lang = 'auto'}) {
    if (lang == 'en') {
      return text.replaceAll('İ', 'i').toLowerCase().replaceAll('\u0307', '');
    }
    if (lang == 'tr') {
      return _applyTrLower(text);
    }
    final detected = detectLanguage(text);
    if (detected == 'tr') {
      return _applyTrLower(text);
    }
    return text.replaceAll('İ', 'i').toLowerCase().replaceAll('\u0307', '');
  }

  static String _unescapeBasicHtml(String s) {
    return s
        .replaceAll('&amp;', '&')
        .replaceAll('&lt;', '<')
        .replaceAll('&gt;', '>')
        .replaceAll('&quot;', '"')
        .replaceAll('&#39;', "'")
        .replaceAll('&apos;', "'")
        .replaceAll('&nbsp;', ' ');
  }

  static String replaceEmojis(String text) {
    var s = text;
    for (final key in _sortedEmojiKeys) {
      if (s.contains(key)) {
        s = s.replaceAll(key, _emojiTokenMap[key]!);
      }
    }
    if (s.contains(':') || s.contains(';') || s.contains('=') || s.contains('<3')) {
      for (final (pat, tok) in _emoticonPatterns) {
        s = s.replaceAll(pat, tok);
      }
    }
    return s;
  }

  static String cleanText(String text, {String lang = 'auto', bool preserveEmoji = true}) {
    var s = _unescapeBasicHtml(text);
    s = s.replaceAll(_brRe, ' ');
    s = s.replaceAll(_tagRe, ' ');
    s = s.replaceAll(_urlRe, ' ');
    s = s.replaceAll(_mentionRe, ' ');
    s = turkishLower(s, lang: lang);
    if (preserveEmoji) {
      s = replaceEmojis(s);
    }
    s = s.replaceAllMapped(_repeatCharRe, (m) {
      final ch = m.group(1)!;
      return '$ch$ch';
    });
    s = s.replaceAllMapped(_punctKeepRe, (m) => ' ${m.group(1)} ');
    s = s.replaceAll(_allowedRe, ' ');
    s = s.replaceAll("'", '');
    s = s.replaceAll(_multiSpaceRe, ' ').trim();
    return s;
  }

  static List<String> tokenize(String text, {String lang = 'auto', bool preserveEmoji = true}) {
    final cleaned = cleanText(text, lang: lang, preserveEmoji: preserveEmoji);
    if (cleaned.isEmpty) return const [];
    return cleaned.split(' ');
  }

  static List<int> encodeTokens(
    List<String> tokens,
    Map<String, int> vocab, {
    int maxLen = 200,
    String truncation = 'post',
    int oovId = 1,
    int padId = 0,
  }) {
    var ids = tokens.map((t) => vocab[t] ?? oovId).toList();
    if (ids.length > maxLen) {
      ids = truncation == 'post' ? ids.sublist(0, maxLen) : ids.sublist(ids.length - maxLen);
    }
    final result = List<int>.filled(maxLen, padId);
    for (var i = 0; i < ids.length; i++) {
      result[i] = ids[i];
    }
    return result;
  }
}
