import React, { createContext, useContext, useState } from 'react'

const AppContext = createContext(null)

export function AppProvider({ children }) {
  const [hairstyleState, setHairstyleState] = useState({
    uploadedImage: null,
    fullImageB64: null,
    detectedFaces: [],
    selectedFaceIndex: 0,
    analysisResult: null,
    selectedRecommendation: null,
    appliedResult: null,
    step: 'upload', // upload | faces | analyse | recommend | result
  })

  const [hairColorState, setHairColorState] = useState({
    uploadedImage: null,
    fullImageB64: null,
    detectedFaces: [],
    selectedFaceIndex: 0,
    analysisResult: null,
    selectedColor: null,
    appliedResult: null,
    step: 'upload',
  })

  const resetHairstyle = () => setHairstyleState({
    uploadedImage: null, fullImageB64: null, detectedFaces: [],
    selectedFaceIndex: 0, analysisResult: null, selectedRecommendation: null,
    appliedResult: null, step: 'upload',
  })

  const resetHairColor = () => setHairColorState({
    uploadedImage: null, fullImageB64: null, detectedFaces: [],
    selectedFaceIndex: 0, analysisResult: null, selectedColor: null,
    appliedResult: null, step: 'upload',
  })

  return (
    <AppContext.Provider value={{
      hairstyleState, setHairstyleState, resetHairstyle,
      hairColorState, setHairColorState, resetHairColor,
    }}>
      {children}
    </AppContext.Provider>
  )
}

export const useAppContext = () => {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useAppContext must be used inside AppProvider')
  return ctx
}
