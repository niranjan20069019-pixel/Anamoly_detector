"use client"

import { toast as sonnerToast } from 'sonner'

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
