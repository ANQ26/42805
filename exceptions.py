class ClothingDetectorError(Exception):
    def __init__(self, message: str, error_code: str = "UNKNOWN_ERROR", details: dict = None):
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self):
        return f"[{self.error_code}] {self.message}"

class ModelLoadError(ClothingDetectorError):
    def __init__(self, message: str, model_path: str = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="MODEL_LOAD_ERROR",
            details={**(details or {}), "model_path": model_path}
        )

class ModelInferenceError(ClothingDetectorError):
    def __init__(self, message: str, details: dict = None):
        super().__init__(
            message=message,
            error_code="MODEL_INFERENCE_ERROR",
            details=details
        )

class InvalidInputError(ClothingDetectorError):
    def __init__(self, message: str, input_type: str = None, input_path: str = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="INVALID_INPUT_ERROR",
            details={**(details or {}), "input_type": input_type, "input_path": input_path}
        )

class InvalidParameterError(ClothingDetectorError):
    def __init__(self, message: str, param_name: str = None, param_value: any = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="INVALID_PARAMETER_ERROR",
            details={**(details or {}), "param_name": param_name, "param_value": param_value}
        )

class ResourceAcquisitionError(ClothingDetectorError):
    def __init__(self, message: str, resource_type: str = None, resource_id: str = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="RESOURCE_ACQUISITION_ERROR",
            details={**(details or {}), "resource_type": resource_type, "resource_id": resource_id}
        )

class ResourceReleaseError(ClothingDetectorError):
    def __init__(self, message: str, resource_type: str = None, resource_id: str = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="RESOURCE_RELEASE_ERROR",
            details={**(details or {}), "resource_type": resource_type, "resource_id": resource_id}
        )

class FileOperationError(ClothingDetectorError):
    def __init__(self, message: str, file_path: str = None, operation: str = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="FILE_OPERATION_ERROR",
            details={**(details or {}), "file_path": file_path, "operation": operation}
        )

class DirectoryPermissionError(ClothingDetectorError):
    def __init__(self, message: str, directory_path: str = None, required_permission: str = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="DIRECTORY_PERMISSION_ERROR",
            details={**(details or {}), "directory_path": directory_path, "required_permission": required_permission}
        )

class VideoEncodingError(ClothingDetectorError):
    def __init__(self, message: str, codec: str = None, output_path: str = None, details: dict = None):
        super().__init__(
            message=message,
            error_code="VIDEO_ENCODING_ERROR",
            details={**(details or {}), "codec": codec, "output_path": output_path}
        )

class DetectionInterruptedError(ClothingDetectorError):
    def __init__(self, message: str = "检测被用户中断", details: dict = None):
        super().__init__(
            message=message,
            error_code="DETECTION_INTERRUPTED",
            details=details
        )

class GUIInitializationError(ClothingDetectorError):
    def __init__(self, message: str, details: dict = None):
        super().__init__(
            message=message,
            error_code="GUI_INITIALIZATION_ERROR",
            details=details
        )
