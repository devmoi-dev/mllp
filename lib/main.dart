import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'dart:io';
import 'dart:math';
import 'ml_service.dart';
import 'live_camera.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'TFLite Demo App',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
        useMaterial3: true,
      ),
      home: const MyHomePage(title: 'TensorFlow Lite Demo'),
    );
  }
}

class MyHomePage extends StatefulWidget {
  const MyHomePage({super.key, required this.title});
  final String title;

  @override
  State<MyHomePage> createState() => _MyHomePageState();
}

class _MyHomePageState extends State<MyHomePage> {
  File? _image;
  List<PredictionResult>? _predictions;
  bool _isProcessing = false;
  bool _isModelLoading = true;
  String _statusMessage = 'Loading AI model...';
  final ImagePicker _picker = ImagePicker();
  final MLService _mlService = MLService();
  
  // Mock categories for fallback
  final List<String> _categories = [
    'Cat', 'Dog', 'Car', 'Person', 'Bird', 'Flower', 
    'Tree', 'Building', 'Food', 'Book', 'Phone', 'Computer'
  ];

  @override
  void initState() {
    super.initState();
    _initializeModel();
  }

  @override
  void dispose() {
    _mlService.dispose();
    super.dispose();
  }

  Future<void> _initializeModel() async {
    setState(() {
      _isModelLoading = true;
      _statusMessage = 'Loading AI model...';
    });

    bool modelLoaded = await _mlService.loadModel();
    
    setState(() {
      _isModelLoading = false;
      if (modelLoaded) {
        _statusMessage = 'AI model ready! Pick an image to classify.';
      } else {
        _statusMessage = 'Model failed to load. Using mock predictions.';
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        title: Text(widget.title),
        centerTitle: true,
        actions: [
          IconButton(
            icon: Icon(_mlService.isModelLoaded ? Icons.psychology : Icons.warning),
            onPressed: () => _showModelInfo(),
            tooltip: 'Model Info',
          ),
        ],
      ),
    body: _isModelLoading 
      ? _buildLoadingScreen()
      : SingleChildScrollView(
        padding: const EdgeInsets.all(16.0),
              child: Column(
                children: [
                  // Status Message
                  if (!_mlService.isModelLoaded)
                    Container(
                      width: double.infinity,
                      padding: EdgeInsets.all(12),
                      margin: EdgeInsets.only(bottom: 16),
                      decoration: BoxDecoration(
                        color: Colors.orange.shade100,
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(color: Colors.orange.shade300),
                      ),
                      child: Row(
                        children: [
                          Icon(Icons.warning, color: Colors.orange.shade700),
                          SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              _statusMessage,
                              style: TextStyle(color: Colors.orange.shade700),
                            ),
                          ),
                        ],
                      ),
                    ),
                  
                  // Image Display Area
                  Container(
                    height: 300,
                    width: double.infinity,
                    decoration: BoxDecoration(
                      border: Border.all(color: Colors.grey.shade300, width: 2),
                      borderRadius: BorderRadius.circular(12),
                      color: Colors.grey.shade50,
                    ),
                    child: _image == null
                        ? Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              const Icon(
                                Icons.image_outlined,
                                size: 80,
                                color: Colors.grey,
                              ),
                              const SizedBox(height: 16),
                              const Text(
                                'No image selected',
                                style: TextStyle(
                                  fontSize: 18,
                                  color: Colors.grey,
                                ),
                              ),
                              const SizedBox(height: 8),
                              Text(
                                _mlService.isModelLoaded 
                                    ? 'Ready for AI classification!'
                                    : 'Using mock predictions',
                                style: TextStyle(
                                  fontSize: 14,
                                  color: Colors.grey.shade500,
                                ),
                              ),
                            ],
                          )
                        : ClipRRect(
                            borderRadius: BorderRadius.circular(10),
                            child: Image.file(
                              _image!,
                              fit: BoxFit.cover,
                              width: double.infinity,
                              height: double.infinity,
                            ),
                          ),
                  ),
                  
                  SizedBox(height: 24),
                  
                  // Processing Indicator
                  if (_isProcessing)
                    Card(
                      child: Padding(
                        padding: EdgeInsets.all(16),
                        child: Row(
                          children: [
                            const SizedBox(
                              width: 20,
                              height: 20,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            ),
                            const SizedBox(width: 16),
                            Text(
                              _mlService.isModelLoaded 
                                  ? 'AI is analyzing image...'
                                  : 'Generating mock predictions...',
                              style: TextStyle(fontSize: 16),
                            ),
                          ],
                        ),
                      ),
                    ),
                  
                  // Predictions Display
                  if (_predictions != null && _predictions!.isNotEmpty && !_isProcessing)
                    Card(
                      elevation: 4,
                      child: Padding(
                        padding: const EdgeInsets.all(16),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Icon(
                                  _mlService.isModelLoaded 
                                      ? Icons.psychology
                                      : Icons.smart_toy,
                                  color: Theme.of(context).primaryColor,
                                ),
                                const SizedBox(width: 8),
                                Expanded(
                                  child: Text(
                                    _mlService.isModelLoaded 
                                        ? 'AI Predictions (MobileNet V1)'
                                        : 'Mock Predictions',
                                    style: TextStyle(
                                      fontSize: 20,
                                      fontWeight: FontWeight.bold,
                                      color: Theme.of(context).primaryColor,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 16),
                            ...(_predictions!.map((prediction) => 
                                _buildPredictionItem(prediction)
                              ).toList()),
                          ],
                        ),
                      ),
                    ),
                  
                  SizedBox(height: 24),
                  
                  // Action Buttons
                  Row(
                    children: [
                      Expanded(
                        child: ElevatedButton.icon(
                          onPressed: _isProcessing ? null : () => _pickImage(ImageSource.gallery),
                          icon: const Icon(Icons.photo_library),
                          label: const Text('Gallery'),
                          style: ElevatedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(vertical: 12),
                          ),
                        ),
                      ),
                      SizedBox(width: 16),
                      Expanded(
                        child: ElevatedButton.icon(
                          onPressed: _isProcessing ? null : () => _pickImage(ImageSource.camera),
                          icon: const Icon(Icons.camera_alt),
                          label: const Text('Camera'),
                          style: ElevatedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(vertical: 12),
                          ),
                        ),
                      ),
                    ],
                  ),

                  const SizedBox(height: 12),
                  Row(
                    children: [
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: () {
                            Navigator.of(context).push(MaterialPageRoute(
                              builder: (_) => const LiveCameraPage(),
                            ));
                          },
                          icon: const Icon(Icons.videocam),
                          label: const Text('Live Camera'),
                        ),
                      ),
                    ],
                  ),
                  
                  if (_image != null && !_isProcessing)
                    Padding(
                      padding: EdgeInsets.only(top: 16),
                      child: Row(
                        children: [
                          Expanded(
                            child: OutlinedButton.icon(
                              onPressed: _clearImage,
                              icon: Icon(Icons.clear),
                              label: Text('Clear Image'),
                            ),
                          ),
                          if (!_mlService.isModelLoaded)
                            SizedBox(width: 16),
                          if (!_mlService.isModelLoaded)
                            Expanded(
                              child: OutlinedButton.icon(
                                onPressed: _initializeModel,
                                icon: const Icon(Icons.refresh),
                                label: const Text('Retry Model'),
                              ),
                            ),
                        ],
                      ),
                    ),
                ],
              ),
            ),
    );
  }

  Widget _buildLoadingScreen() {
    return Center(
          child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          SizedBox(
            width: 60,
            height: 60,
            child: const CircularProgressIndicator(strokeWidth: 4),
          ),
          SizedBox(height: 24),
          const Text(
            'Loading AI Model...',
            style: TextStyle(
              fontSize: 20,
              fontWeight: FontWeight.w500,
            ),
          ),
          SizedBox(height: 8),
          Text(
            'This may take a few seconds',
            style: TextStyle(
              fontSize: 14,
              color: Colors.grey.shade600,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPredictionItem(PredictionResult prediction) {
    return Container(
      margin: EdgeInsets.only(bottom: 12),
      child: Column(
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Expanded(
                child: Text(
                  prediction.label,
                  style: TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
              Container(
                padding: EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                decoration: BoxDecoration(
                  color: _getConfidenceColor(prediction.confidence),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Text(
                  '${prediction.confidence.toStringAsFixed(1)}%',
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          SizedBox(height: 4),
          LinearProgressIndicator(
            value: prediction.confidence / 100,
            backgroundColor: Colors.grey.shade200,
            valueColor: AlwaysStoppedAnimation<Color>(
              _getConfidenceColor(prediction.confidence)
            ),
          ),
        ],
      ),
    );
  }

  Color _getConfidenceColor(double confidence) {
    if (confidence >= 50) return Colors.green;
    if (confidence >= 25) return Colors.orange;
    return Colors.red;
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? image = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 85,
      );
      
      if (image != null) {
        setState(() {
          _image = File(image.path);
          _isProcessing = true;
          _predictions = null;
        });
        
        await _processImage();
      }
    } catch (e) {
      _showErrorDialog('Failed to pick image: $e');
    }
  }

  Future<void> _processImage() async {
    if (_image == null) return;

    try {
      if (_mlService.isModelLoaded) {
        // Use real ML model
        List<PredictionResult> results = await _mlService.classifyImage(_image!);
        setState(() {
          _predictions = results;
          _isProcessing = false;
        });
      } else {
        // Fallback to mock predictions
        await _generateMockPredictions();
      }
    } catch (e) {
      debugPrint('Error processing image: $e');
      _showErrorDialog('Failed to process image: $e');
      await _generateMockPredictions(); // Fallback
    }
  }

  Future<void> _generateMockPredictions() async {
    // Simulate processing delay
    await Future.delayed(Duration(milliseconds: 1500 + Random().nextInt(1000)));
    
    // Generate mock predictions
    final random = Random();
    final predictions = <PredictionResult>[];
    final usedCategories = <String>[];
    
    // Generate 3-5 predictions
    final numPredictions = 3 + random.nextInt(3);
    
    for (int i = 0; i < numPredictions; i++) {
      String category;
      do {
        category = _categories[random.nextInt(_categories.length)];
      } while (usedCategories.contains(category));
      
      usedCategories.add(category);
      
      // Generate realistic confidence scores
      double confidence;
      if (i == 0) {
        confidence = 60 + random.nextDouble() * 35; // 60-95% for top prediction
      } else if (i == 1) {
        confidence = 30 + random.nextDouble() * 30; // 30-60% for second
      } else {
        confidence = 5 + random.nextDouble() * 25; // 5-30% for others
      }
      
      predictions.add(PredictionResult(
        label: category,
        confidence: confidence,
      ));
    }
    
    // Sort by confidence
    predictions.sort((a, b) => b.confidence.compareTo(a.confidence));
    
    setState(() {
      _predictions = predictions;
      _isProcessing = false;
    });
  }

  void _clearImage() {
    setState(() {
      _image = null;
      _predictions = null;
    });
  }

  void _showModelInfo() {
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: Text('Model Information'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Status: ${_mlService.isModelLoaded ? "Loaded" : "Failed"}'),
            SizedBox(height: 8),
            Text('Model: MobileNet V1 Quantized'),
            SizedBox(height: 8),
            Text('Input Size: 224x224x3'),
            SizedBox(height: 8),
            Text('Classes: 1000+ ImageNet categories'),
            if (!_mlService.isModelLoaded) ...[
              SizedBox(height: 12),
              Text(
                'The model failed to load. Make sure the model files are in assets/models/',
                style: TextStyle(color: Colors.red.shade700, fontSize: 12),
              ),
            ],
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: Text('OK'),
          ),
        ],
      ),
    );
  }

  void _showErrorDialog(String message) {
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: Text('Error'),
        content: Text(message),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: Text('OK'),
          ),
        ],
      ),
    );
  }
}