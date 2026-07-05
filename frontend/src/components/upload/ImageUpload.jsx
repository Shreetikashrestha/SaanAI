import React, { useCallback, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion } from 'framer-motion'
import { Upload, Image as ImageIcon, X } from 'lucide-react'

const MAX_SIZE = 16 * 1024 * 1024 // 16 MB
const ACCEPTED = { 'image/*': ['.jpg', '.jpeg', '.png', '.webp'] }

export default function ImageUpload({ onImageSelected, preview, onClear }) {
  const [error, setError] = useState(null)

  const onDrop = useCallback((accepted, rejected) => {
    setError(null)
    if (rejected.length > 0) {
      setError('Invalid file. Please upload a JPG, PNG, or WEBP image under 16 MB.')
      return
    }
    if (accepted.length > 0) {
      onImageSelected(accepted[0])
    }
  }, [onImageSelected])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED,
    maxSize: MAX_SIZE,
    multiple: false,
  })

  if (preview) {
    return (
      <motion.div
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        className="relative rounded-2xl overflow-hidden border border-white/10 group"
      >
        <img
          src={preview}
          alt="Uploaded preview"
          className="w-full max-h-96 object-contain bg-gray-900"
        />
        <button
          onClick={onClear}
          className="absolute top-3 right-3 w-8 h-8 rounded-full bg-gray-900/90 text-white hover:bg-rose/80 flex items-center justify-center transition-colors"
        >
          <X size={16} />
        </button>
        <div className="absolute bottom-3 left-3 bg-gray-900/80 backdrop-blur px-3 py-1 rounded-full text-xs text-gray-300">
          Image uploaded
        </div>
      </motion.div>
    )
  }

  return (
    <div>
      <div
        {...getRootProps()}
        className={`border-2 border-dashed rounded-2xl p-10 text-center cursor-pointer transition-all duration-200 ${
          isDragActive
            ? 'border-primary bg-primary/10 scale-[1.01]'
            : 'border-white/20 hover:border-primary/60 hover:bg-white/5'
        }`}
      >
        <input {...getInputProps()} />
        <div className="flex flex-col items-center gap-4">
          <div className={`w-16 h-16 rounded-2xl flex items-center justify-center transition-colors ${
            isDragActive ? 'bg-primary text-white' : 'bg-white/10 text-gray-400'
          }`}>
            {isDragActive ? <Upload size={28} /> : <ImageIcon size={28} />}
          </div>
          <div>
            <p className="text-white font-medium text-lg">
              {isDragActive ? 'Drop your photo here' : 'Upload your photo'}
            </p>
            <p className="text-gray-400 text-sm mt-1">
              Drag & drop or click to browse · JPG, PNG, WEBP · Max 16 MB
            </p>
          </div>
          <button type="button" className="btn-primary text-sm px-5 py-2.5">
            Choose Photo
          </button>
        </div>
      </div>
      {error && (
        <p className="mt-2 text-rose text-sm text-center">{error}</p>
      )}
    </div>
  )
}
