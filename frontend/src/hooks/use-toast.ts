"use client"

import { toast as sonnerToast } from 'sonner'

export function useToast() {
  return {
    toast: (props: {
      title?: string
      description?: string
      action?: React.ReactNode
      variant?: 'default' | 'destructive'
    }) => {
      return sonnerToast(props.description ?? props.title ?? '', {
        ...props,
      })
    },
    dismiss: () => undefined,
  }
}

export function toast(props: {
  title?: string
  description?: string
  action?: React.ReactNode
  variant?: 'default' | 'destructive'
}) {
  return sonnerToast(props.description ?? props.title ?? '', {
    ...props,
  })
}
