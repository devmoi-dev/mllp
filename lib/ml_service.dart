import 'dart:io';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;

class MLService {
  static const String modelPath = 'assets/model.tflite';
  static const String labelsPath = 'assets/labels.txt';
  
  Interpreter? _interpreter;
  List<String>? _labels;
  bool _isModelLoaded = false;
  bool _isDetectionModel = false;

  // Model input/output specs for MobileNet V1 Quantized
  static const int inputSize = 224;
  static const int numClasses = 1001;

  bool get isModelLoaded => _isModelLoaded;

  Future<bool> loadModel() async {
    try {
      debugPrint('Loading TensorFlow Lite model...');

      // Load the model
      _interpreter = await Interpreter.fromAsset(modelPath);

      // Load labels
      String labelsData = await rootBundle.loadString(labelsPath);
      _labels = labelsData.split('\n')
          .where((line) => line.trim().isNotEmpty)
          .toList();
      
      _isModelLoaded = true;
  debugPrint('Model loaded successfully! Classes: ${_labels?.length}');
      
      // Print model input/output info
  var inputTensors = _interpreter!.getInputTensors();
  var outputTensors = _interpreter!.getOutputTensors();
      
  debugPrint('Input shape: ${inputTensors.first.shape}');
  debugPrint('Output shape: ${outputTensors.first.shape}');

      // Heuristic: detection models expose multiple output tensors
      // (commonly: boxes, classes, scores, num_detections).
      _isDetectionModel = outputTensors.length >= 4;
      debugPrint('Model type heuristic: isDetectionModel=$_isDetectionModel');
      
      return true;
    } catch (e) {
      debugPrint('Failed to load model: $e');
      _isModelLoaded = false;
      return false;
    }
  }

  /// Run object detection on raw RGB bytes. Supports SSD-style TFLite outputs
  /// (boxes, classes, scores, num_detections). Returns empty list if model
  /// appears to be a classifier or outputs don't match expected shapes.
  Future<List<DetectionResult>> detectImageBytes(Uint8List rgbBytes, int width, int height,
      {double scoreThreshold = 0.5}) async {
    if (!_isModelLoaded || _interpreter == null || _labels == null) {
      throw Exception('Model not loaded');
    }

  // Resize to model input
    final resized = _resizeRgbUint8List(rgbBytes, width, height, inputSize, inputSize);
    final input = _bytesTo4dList(resized, inputSize, inputSize);

    // Inspect outputs to determine if this is a detection model
    final outputTensors = _interpreter!.getOutputTensors();
    if (outputTensors.length < 4) {
      // Not a detection model (likely a classifier)
      debugPrint('detectImageBytes: interpreter outputs < 4 (${outputTensors.length}), likely a classifier.');
      if (kDebugMode) {
        for (var t in outputTensors) {
          debugPrint('  out tensor shape: ${t.shape}');
        }
      }
      return [];
    }

    // Assume SSD-style: boxes [1, N, 4], classes [1, N], scores [1, N], num [1]
    final boxesShape = outputTensors[0].shape; // e.g., [1, 10, 4]
    final scoresShape = outputTensors[2].shape; // e.g., [1, 10]

    if (boxesShape.length != 3 || scoresShape.length != 2) {
      return [];
    }

    final int numDetections = boxesShape[1];
  debugPrint('detectImageBytes: detected-output-shapes boxes=$boxesShape, scores=$scoresShape, numDetections=$numDetections');

    // Prepare output containers
    var boxes = List.generate(1, (_) => List.generate(numDetections, (_) => List.filled(4, 0.0)));
    var classes = List.generate(1, (_) => List.filled(numDetections, 0.0));
    var scores = List.generate(1, (_) => List.filled(numDetections, 0.0));
    var num = List.filled(1, 0.0);

    final outputs = <int, Object>{
      0: boxes,
      1: classes,
      2: scores,
      3: num,
    };

    // Run inference with multiple outputs
    _interpreter!.runForMultipleInputs([input], outputs);

    final int detected = num[0].toInt().clamp(0, numDetections);
    final List<DetectionResult> results = [];

    for (int i = 0; i < detected; i++) {
      final double s = scores[0][i];
      if (s < scoreThreshold) continue;

      final List<double> box = boxes[0][i].map((v) => v.toDouble()).toList();
      // box expected as [ymin, xmin, ymax, xmax] normalized
      final double ymin = box[0];
      final double xmin = box[1];
      final double ymax = box[2];
      final double xmax = box[3];

      final int classIndex = classes[0][i].toInt();
      final String label = (classIndex < _labels!.length) ? _labels![classIndex] : 'N/A';

      results.add(DetectionResult(
        label: label.replaceAll(RegExp(r'^\d+\s*'), ''),
        confidence: s * 100.0,
        left: xmin,
        top: ymin,
        right: xmax,
        bottom: ymax,
      ));
    }

    return results;
  }

  bool get isDetectionModel => _isDetectionModel;

  Future<List<PredictionResult>> classifyImage(File imageFile) async {
    if (!_isModelLoaded || _interpreter == null || _labels == null) {
      throw Exception('Model not loaded');
    }

    try {
      // Read and decode image
      Uint8List imageBytes = await imageFile.readAsBytes();
      img.Image? image = img.decodeImage(imageBytes);
      
      if (image == null) {
        throw Exception('Failed to decode image');
      }

      // Preprocess image
      img.Image resizedImage = img.copyResize(
        image,
        width: inputSize,
        height: inputSize,
      );

      // Convert to input tensor (quantized model expects uint8)
      Uint8List inputBytes = _imageToByteListUint8(resizedImage);

      // Convert flat bytes to nested List<int> of shape [1, inputSize, inputSize, 3]
      final input = _bytesTo4dList(inputBytes, inputSize, inputSize);

      // Prepare output tensor as nested list [1, numClasses]
      var output = List.generate(1, (_) => List.filled(numClasses, 0));

      // Run inference
      _interpreter!.run(input, output);

      // Process results
      List<PredictionResult> results = _processOutput(output[0].cast<int>());
      
      return results;
      
    } catch (e) {
      debugPrint('Classification error: $e');
      rethrow;
    }
  }

  /// Classify an RGB byte buffer with given width/height (bytes in RGBRGB... order)
  Future<List<PredictionResult>> classifyImageBytes(Uint8List rgbBytes, int width, int height) async {
    if (!_isModelLoaded || _interpreter == null || _labels == null) {
      throw Exception('Model not loaded');
    }

    try {
      // Resize bytes to inputSize x inputSize using a simple nearest-neighbor approach
      final resized = _resizeRgbUint8List(rgbBytes, width, height, inputSize, inputSize);

      // Convert flat bytes to nested List<int> of shape [1, inputSize, inputSize, 3]
      final input = _bytesTo4dList(resized, inputSize, inputSize);

      var output = List.generate(1, (_) => List.filled(numClasses, 0));

      _interpreter!.run(input, output);

      return _processOutput(output[0].cast<int>());
    } catch (e) {
      debugPrint('Classification (bytes) error: $e');
      rethrow;
    }
  }

  // Nearest-neighbor resize for raw RGB bytes
  Uint8List _resizeRgbUint8List(Uint8List src, int srcW, int srcH, int dstW, int dstH) {
    final out = Uint8List(dstW * dstH * 3);
    for (int y = 0; y < dstH; y++) {
      final int sy = (y * srcH ~/ dstH);
      for (int x = 0; x < dstW; x++) {
        final int sx = (x * srcW ~/ dstW);
        final int srcIndex = (sy * srcW + sx) * 3;
        final int dstIndex = (y * dstW + x) * 3;
        out[dstIndex] = src[srcIndex];
        out[dstIndex + 1] = src[srcIndex + 1];
        out[dstIndex + 2] = src[srcIndex + 2];
      }
    }
    return out;
  }

  Uint8List _imageToByteListUint8(img.Image image) {
    final convertedBytes = Uint8List(1 * inputSize * inputSize * 3);
    final bytes = convertedBytes;
    int pixelIndex = 0;

    for (int i = 0; i < inputSize; i++) {
      for (int j = 0; j < inputSize; j++) {
        final pixel = image.getPixel(j, i);
        // For quantized models, we don't normalize - just use raw RGB values
        bytes[pixelIndex++] = pixel.r.toInt();
        bytes[pixelIndex++] = pixel.g.toInt();
        bytes[pixelIndex++] = pixel.b.toInt();
      }
    }

    return convertedBytes;
  }

  // Helper to convert flat bytes to nested 4D list expected by interpreter
  List<List<List<List<int>>>> _bytesTo4dList(Uint8List bytes, int height, int width) {
    int offset = 0;
    return [
      List.generate(height, (y) {
        return List.generate(width, (x) {
          return List.generate(3, (c) {
            return bytes[offset++];
          });
        });
      })
    ];
  }

  List<PredictionResult> _processOutput(List<int> output) {
    // Convert quantized output to probabilities
    List<double> probabilities = output.map((value) => value / 255.0).toList();
    
    // Create indexed list for sorting
    List<MapEntry<int, double>> indexed = [];
    for (int i = 0; i < probabilities.length; i++) {
      indexed.add(MapEntry(i, probabilities[i]));
    }
    
    // Sort by probability (descending)
    indexed.sort((a, b) => b.value.compareTo(a.value));
    
    // Get top 5 predictions
    List<PredictionResult> results = [];
    for (int i = 0; i < 5 && i < indexed.length; i++) {
      int labelIndex = indexed[i].key;
      double confidence = indexed[i].value * 100;
      
      String label = labelIndex < _labels!.length 
          ? _labels![labelIndex] 
          : 'Unknown';
      
      // Clean up label (remove index numbers if present)
      label = label.replaceAll(RegExp(r'^\d+\s*'), '');
      
      results.add(PredictionResult(
        label: label,
        confidence: confidence,
      ));
    }
    
    return results;
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isModelLoaded = false;
  }
}

class PredictionResult {
  final String label;
  final double confidence;
  
  PredictionResult({
    required this.label,
    required this.confidence,
  });
  
  @override
  String toString() => '$label (${confidence.toStringAsFixed(1)}%)';
}

class DetectionResult {
  final String label;
  final double confidence;
  // Normalized coordinates [0..1]
  final double left;
  final double top;
  final double right;
  final double bottom;

  DetectionResult({
    required this.label,
    required this.confidence,
    required this.left,
    required this.top,
    required this.right,
    required this.bottom,
  });

  @override
  String toString() => '$label ${confidence.toStringAsFixed(1)}%';
}