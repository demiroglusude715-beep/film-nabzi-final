import 'dart:convert';
import 'package:shared_preferences/shared_preferences.dart';

class HistoryEntry {
  final String text;
  final String lang;
  final String label;
  final double posProb;
  final String timestampIso;

  const HistoryEntry({
    required this.text,
    required this.lang,
    required this.label,
    required this.posProb,
    required this.timestampIso,
  });

  Map<String, dynamic> toJson() => {
        'text': text,
        'lang': lang,
        'label': label,
        'posProb': posProb,
        'timestampIso': timestampIso,
      };

  factory HistoryEntry.fromJson(Map<String, dynamic> m) => HistoryEntry(
        text: (m['text'] ?? '').toString(),
        lang: (m['lang'] ?? 'unknown').toString(),
        label: (m['label'] ?? 'Kararsız').toString(),
        posProb: (m['posProb'] as num?)?.toDouble() ?? 0.5,
        timestampIso: (m['timestampIso'] ?? '').toString(),
      );
}

class HistoryService {
  static const _key = 'film_nabzi_history_v1';

  Future<List<HistoryEntry>> load() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getStringList(_key) ?? const [];
    return raw
        .map((s) {
          try {
            return HistoryEntry.fromJson(jsonDecode(s) as Map<String, dynamic>);
          } catch (_) {
            return null;
          }
        })
        .whereType<HistoryEntry>()
        .toList();
  }

  Future<void> add(HistoryEntry entry) async {
    final prefs = await SharedPreferences.getInstance();
    final current = prefs.getStringList(_key) ?? <String>[];
    final next = [jsonEncode(entry.toJson()), ...current].take(50).toList();
    await prefs.setStringList(_key, next);
  }

  Future<void> clear() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(_key);
  }
}
