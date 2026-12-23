import 'package:flutter/material.dart';

class FilmNabziPalette {
  static const midnight = Color(0xFF0F1B2E);
  static const navyCard = Color(0xFF16263F);
  static const coral = Color(0xFFE14D6A);
  static const amber = Color(0xFFF4B942);
  static const teal = Color(0xFF2B7A78);
  static const tealBright = Color(0xFF3DA6A2);
  static const slateLight = Color(0xFFF4F6FA);
  static const slateBorder = Color(0xFFDDE3EC);
}

ThemeData buildLightTheme() {
  final scheme = ColorScheme.fromSeed(
    seedColor: FilmNabziPalette.midnight,
    brightness: Brightness.light,
    primary: FilmNabziPalette.midnight,
    secondary: FilmNabziPalette.coral,
    tertiary: FilmNabziPalette.amber,
    surface: Colors.white,
  );
  return ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    scaffoldBackgroundColor: FilmNabziPalette.slateLight,
    appBarTheme: const AppBarTheme(
      backgroundColor: FilmNabziPalette.slateLight,
      foregroundColor: FilmNabziPalette.midnight,
      elevation: 0,
      centerTitle: false,
      titleTextStyle: TextStyle(
        color: FilmNabziPalette.midnight,
        fontSize: 20,
        fontWeight: FontWeight.w700,
        letterSpacing: -0.3,
      ),
    ),
    cardTheme: CardThemeData(
      color: Colors.white,
      elevation: 0,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(18),
        side: const BorderSide(color: FilmNabziPalette.slateBorder),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: Colors.white,
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: FilmNabziPalette.slateBorder),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: FilmNabziPalette.slateBorder),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: FilmNabziPalette.coral, width: 1.8),
      ),
    ),
  );
}

ThemeData buildDarkTheme() {
  final scheme = ColorScheme.fromSeed(
    seedColor: FilmNabziPalette.coral,
    brightness: Brightness.dark,
    primary: FilmNabziPalette.amber,
    secondary: FilmNabziPalette.coral,
    tertiary: FilmNabziPalette.tealBright,
    surface: FilmNabziPalette.navyCard,
  );
  return ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    scaffoldBackgroundColor: FilmNabziPalette.midnight,
    appBarTheme: const AppBarTheme(
      backgroundColor: FilmNabziPalette.midnight,
      foregroundColor: Colors.white,
      elevation: 0,
      centerTitle: false,
      titleTextStyle: TextStyle(
        color: Colors.white,
        fontSize: 20,
        fontWeight: FontWeight.w700,
        letterSpacing: -0.3,
      ),
    ),
    cardTheme: CardThemeData(
      color: FilmNabziPalette.navyCard,
      elevation: 0,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(18),
        side: const BorderSide(color: Color(0xFF243A5E)),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: const Color(0xFF122036),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: Color(0xFF243A5E)),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: Color(0xFF243A5E)),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: FilmNabziPalette.coral, width: 1.8),
      ),
    ),
  );
}
