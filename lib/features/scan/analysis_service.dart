import 'package:flutter/services.dart';

import 'dart:math';
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';
import 'package:image_picker/image_picker.dart';

import 'analysis_result.dart';

class AnalysisException implements Exception {
  final String message;

  const AnalysisException(this.message);

  @override
  String toString() => message;
}

class AnalysisService {
  static Future<String> installation() async =>
      (await const MethodChannel('agriguard/install')
          .invokeMethod<String>('id'))!;
  static String newRequest() {
    final random = Random.secure();
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replaceAllMapped(
      RegExp('[xy]'),
      (m) => (m[0] == 'x' ? random.nextInt(16) : 8 + random.nextInt(4))
          .toRadixString(16),
    );
  }

  static Future<Map<String, dynamic>> community(
    String path, {
    Map<String, dynamic>? profile,
  }) async {
    final uri = Uri.parse('$baseUrl/$path');
    final headers = {
      'X-Installation-ID': await installation(),
      'Content-Type': 'application/json',
    };
    final response =
        await (profile == null
                ? http.get(uri, headers: headers)
                : http.put(
                    uri,
                    headers: headers,
                    body: utf8.encode(jsonEncode(profile)),
                  ))
            .timeout(const Duration(seconds: 15));
    if (response.statusCode != 200) {
      throw const AnalysisException('Could not complete request.');
    }
    return jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>;
  }

  static Future<dynamic> reports(
    String path, {
    bool delete = false,
    Map<String, String>? filters,
  }) async {
    final uri = Uri.parse('$baseUrl/scans$path')
        .replace(queryParameters: filters);
    final headers = {'X-Installation-ID': await installation()};
    final response =
        await (delete
                ? http.delete(uri, headers: headers)
                : http.get(uri, headers: headers))
            .timeout(const Duration(seconds: 15));
    if (response.statusCode == 204) return null;
    if (response.statusCode != 200) {
      throw const AnalysisException(
        'Report unavailable. Refresh and try again.',
      );
    }
    return jsonDecode(utf8.decode(response.bodyBytes));
  }

  // Android emulator address for reaching your Windows computer.
  static const String baseUrl = String.fromEnvironment(
    'AGRIGUARD_API_URL',
    defaultValue: 'http://10.0.2.2:8000',
  );

  static Future<AnalysisResult> analyzeCrop({
    required XFile image,
    String? requestId,
    required String crop,
    required ScanMode mode,
  }) async {
    if (!mode.crops.contains(crop)) {
      throw const AnalysisException('Choose a supported crop for this mode.');
    }
    final extension = image.path.split('.').last.toLowerCase();

    final MediaType contentType;

    switch (extension) {
      case 'jpg':
      case 'jpeg':
        contentType = MediaType('image', 'jpeg');
        break;
      case 'png':
        contentType = MediaType('image', 'png');
        break;
      case 'webp':
        contentType = MediaType('image', 'webp');
        break;
      default:
        throw const AnalysisException(
          'Unsupported image format. Please use JPEG, PNG or WebP.',
        );
    }

    final client = http.Client();
    try {
      final size = await image.length();
      if (size == 0 || size > 8388608) {
        throw const AnalysisException('Choose a non-empty photo up to 8 MB.');
      }
      final request = http.MultipartRequest(
        'POST',
        Uri.parse('$baseUrl/analyze'),
      );

      if (requestId != null) {
        request.headers['X-Installation-ID'] = await installation();
        request.fields['request_id'] = requestId;
      }
      request.fields['mode'] = mode.name;
      request.fields['crop'] = crop;

      request.files.add(
        await http.MultipartFile.fromPath(
          'image',
          image.path,
          contentType: contentType,
        ),
      );

      final response = await client
          .send(request)
          .then(http.Response.fromStream)
          .timeout(const Duration(seconds: 60));
      if (response.statusCode >= 500) {
        throw const AnalysisException(
          'Analysis service unavailable. Please try again.',
        );
      }
      final Map<String, dynamic> responseData;

      try {
        responseData =
            jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>;
      } catch (_) {
        throw const AnalysisException(
          'The server returned an invalid response.',
        );
      }

      if (response.statusCode != 200) {
        final detail =
            responseData['detail']?.toString() ??
            'Analysis failed. Please try again.';

        throw AnalysisException(detail);
      }

      try {
        final result = AnalysisResult.fromJson(responseData);
        if ((requestId != null && responseData["scan_id"] is! String) ||
            result.mode != mode ||
            result.crop != crop) {
          throw const FormatException();
        }
        return result;
      } catch (_) {
        throw const AnalysisException(
          'Unexpected analysis response. Please retry.',
        );
      }
    } on AnalysisException {
      rethrow;
    } on SocketException {
      throw const AnalysisException(
        'Cannot connect to AgriGuard server. Check that your backend is running.',
      );
    } on TimeoutException {
      throw const AnalysisException(
        'The server took too long to respond. Please try again.',
      );
    } on http.ClientException {
      throw const AnalysisException('Could not communicate with the server.');
    } catch (_) {
      throw const AnalysisException(
        "Could not read or send this photo. Select another image.",
      );
    } finally {
      client.close();
    }
  }
}
