import { Slot } from '@radix-ui/react-slot'
import { cva, type VariantProps } from 'class-variance-authority'
import type { ComponentProps } from 'react'
import { cn } from '../../lib/utils'

const buttonVariants = cva(
  'inline-flex shrink-0 items-center justify-center gap-2 rounded-[10px] px-4 py-2.5 text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary disabled:pointer-events-none disabled:opacity-45 [&_svg]:size-4',
  { variants: { variant: {
    default: 'bg-primary text-white shadow-sm hover:bg-[#6350d6]',
    outline: 'border border-line bg-white text-ink hover:bg-[#f7f6fd]',
    ghost: 'text-muted hover:bg-[#f2effe] hover:text-primary',
    white: 'bg-white text-[#5643c2] shadow-sm hover:bg-[#f0ecff]',
  } }, defaultVariants: { variant: 'default' } },
)

export function Button({ className, variant, asChild, ...props }: ComponentProps<'button'> & VariantProps<typeof buttonVariants> & { asChild?: boolean }) {
  const Component = asChild ? Slot : 'button'
  return <Component className={cn(buttonVariants({ variant }), className)} {...props} />
}
